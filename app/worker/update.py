"""直近数時間のひまわりの観測を、Webアプリが読む画像とlatest.jsonにする。

    pip install h5py numpy omfiles pillow scipy
    python app/worker/update.py            # 1回だけ更新する
    python app/worker/update.py --watch    # 動かし続け、新しい観測が届くたびに更新する

観測は10分ごとで、NOAAのAWSには観測の開始から20分ほどで届く。何度実行しても、まだ処理していない時刻だけを処理する。

出力(--output、既定はapp/data):
  latest.json                        範囲、時刻ごとの画像の名前、次の時刻までの雲の動き。最後に置き換える
  <日付>-<時刻>-storms-<印>.png      積乱雲。10分ごと
  <日付>-<時刻>-layers-<印>.png      下層・中層・上層の雲。30分ごとと、両端の時刻
  <日付>-<時刻>-wind-<印>.png        地上10mの風。1時間ごと
  <日付>-<時刻>-rain-<印>.png        雨と雪。10分ごと。レーダーの観測がなければ予報だけで作る
中身が変わると<印>も変わるので、画像はいつまでもキャッシュしてよい。

読んだ観測と途中の結果は--cacheに置き、使わなくなったものから消す。
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time as clock
import traceback
import urllib.error
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import himawari_clouds as himawari  # noqa: E402

VERSION = 3  # 画像の作り方を変えたら増やす。cacheと画像がすべて作り直される
EVERY = timedelta(minutes=10)
FIELDS = {"CldTopHght": np.int16, "CldOptDpth": np.float16, "CloudType": np.uint8}
STAMP = "%Y%m%d-%H%M"
# 前の画面を開いている人のために、latest.jsonから外れた画像もしばらく残す
GRACE = timedelta(hours=1)
WIND_STEP = 0.1  # 風の格子間隔(度)
RAIN_STEP = 0.04  # 雨と雪の格子間隔(度)
# 予報のファイルを読み直す間隔(秒)。MSMは3時間、ECMWFは6時間ごとに更新される
MODEL_LIFETIME = 3 * 3600
# 読み直せないとき、前に読んだ予報を使い続ける時間(秒)
MODEL_LIMIT = 36 * 3600

stamp = lambda time: f"{time:{STAMP}}"
digest = lambda *parts: hashlib.sha1(repr((VERSION, parts)).encode()).hexdigest()[:10]


def write(path, save):
    """書きかけのファイルが読まれないよう、別の名前で書いてから置き換える"""
    temporary = path.with_name(f".{os.getpid()}-{path.name}")
    try:
        save(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_arrays(path, **arrays):
    def save(temporary):
        with open(temporary, "wb") as file:
            np.savez(file, **arrays)

    write(path, save)


def read_grid(path):
    with np.load(path) as file:
        return {name: file[name].astype(np.float32) for name in FIELDS}


def file_time(path):
    """ファイルの名前に入っている、最初の時刻"""
    return datetime.strptime("-".join(path.stem.split("-")[1:3]), STAMP)


def read_frame(path):
    with np.load(path) as file:
        return [file[name].astype(np.float32) for name in ("top", "core", "anvil", "stage")]


# ここから下の4つは、別のプロセスで動かす


def fetch(time, path, bounds, step):
    """1時刻の観測を読む。まだ届いていなければFalse"""
    try:
        grid = himawari.load(time, bounds, step)
    except SystemExit:  # 雲プロダクトがまだない
        return False
    save_arrays(path, **{name: np.nan_to_num(grid[name], nan=-999).astype(kind) for name, kind in FIELDS.items()})
    return True


def find_storms(path, paths, bounds, step, models):
    """modelsがあれば、その中のCAPEで、積乱雲の育たない所を除く"""
    grids = [read_grid(p) for p in paths]
    if models:
        for grid, p in zip(grids, paths):
            grid["CAPE"] = himawari.read_cape(file_time(p), bounds, step, models)
    top, core, anvil, _, stage = himawari.storms(grids[0], step, grids[1:])
    save_arrays(path, **{name: np.asarray(v, np.float32) for name, v in zip(("top", "core", "anvil", "stage"), (top, core, anvil, stage))})


def find_motion(path, before, after, minutes, step):
    save_arrays(path, motion=himawari.motion_field(read_grid(before), read_grid(after), step * 111, minutes, 1.0, step))


def draw(storm_path, layer_path, time, frame, neighbours, grid, bounds, step, msm):
    """1時刻の画像を書く。layer_pathがなければ積乱雲だけ"""
    around = [(read_frame(other), np.load(motion)["motion"], seconds) for other, motion, seconds in neighbours]
    settled = himawari.settle(read_frame(frame), around, step * 111)
    if not storm_path.exists():
        write(storm_path, lambda p: himawari.save_storms(p, *settled))
    if layer_path and not layer_path.exists():
        gpv = himawari.read_msm(time, bounds, step, msm) if msm else None
        write(layer_path, lambda p: himawari.save_layers(p, *himawari.layers(read_grid(grid), settled[2], step, gpv)))


class Updater:
    def __init__(self, args):
        self.args = args
        self.cache = args.cache / digest(args.bounds, args.step)
        for folder in (args.output, self.cache):
            folder.mkdir(parents=True, exist_ok=True)

    def path(self, kind, *times):
        return self.cache / f"{kind}-{'-'.join(map(stamp, times))}.npz"

    def model_files(self, wanted):
        """予報のファイルをそろえる。wantedは{ファイル名: URL}。@returns 置いた場所。1つでも欠けていればNone"""
        folder = self.cache / "models"
        folder.mkdir(exist_ok=True)
        age = lambda path: clock.time() - path.stat().st_mtime
        for old in folder.glob("*.om"):
            if age(old) > MODEL_LIMIT:
                old.unlink()
        for name, url in wanted.items():
            path = folder / name
            if path.exists() and age(path) < MODEL_LIFETIME:
                continue
            try:
                write(path, lambda p: himawari.download(url, p))
            except OSError as error:
                print(f"注意: 予報{name}を読めませんでした({error})", flush=True)
        return folder if all((folder / name).exists() for name in wanted) else None

    def msm(self, times):
        hours = {t.replace(minute=0) + timedelta(hours=n) for t in times for n in (0, 1)}
        chunks = {int(t.replace(tzinfo=timezone.utc).timestamp()) // 3600 // himawari.MSM_HOURS for t in hours}
        return self.model_files({f"cloud_cover_{n}-{c}.om": f"{himawari.MSM}/cloud_cover_{n}/chunk_{c}.om" for c in chunks for n in ("low", "mid")})

    def wind(self, first, last):
        """firstからlastまでを挟む、1時間ごとの風の画像。@returns [(時刻, 画像)]。読めなければ空"""
        times, t = [], first.replace(minute=0)
        while not times or times[-1] < last:
            times.append(t)
            t += timedelta(hours=1)
        chunk = lambda t: int(t.replace(tzinfo=timezone.utc).timestamp()) // 3600 // himawari.MSM_HOURS
        folder = self.model_files({f"{name}-{c}.om": f"{himawari.MSM}/{name}/chunk_{c}.om" for c in {chunk(t) for t in times} for name in himawari.WIND})
        images = []
        for t in times if folder else ():
            east, north = himawari.read_wind(t, self.args.bounds, WIND_STEP, folder)
            # 予報が新しくなると、同じ時刻でも中身が変わる
            path = self.args.output / f"{stamp(t)}-wind-{digest(east.round(1).tobytes(), north.round(1).tobytes())}.png"
            if not path.exists():
                write(path, lambda p: himawari.save_wind(p, east, north))
            images.append((t, path))
        return images

    def nowcast(self, times):
        """レーダーで観測した降水。@returns {時刻: cacheの中のファイル}。読めなかった時刻は入らない"""
        found = {}
        for t in reversed(times):
            path = self.path("nowcast", t)
            if not path.exists():
                try:
                    rate = himawari.read_nowcast(t, self.args.bounds, RAIN_STEP)
                except Exception as error:
                    print(f"注意: {t:%m-%d %H:%M} UTCのナウキャストを読めませんでした({error!r})", flush=True)
                    if not found:  # 新しい時刻から順に見ている。最初に失敗したら、置き場所が変わったか、つながらない
                        break
                    continue
                save_arrays(path, rate=rate.astype(np.float32))
            found[t] = path
        return found

    def rain(self, times, grid, radar):
        """雨と雪の画像。radarはnowcastの結果。@returns [(時刻, 画像)]。読めなければ空"""
        hours = {t.replace(minute=0) + timedelta(hours=n) for t in times for n in (0, 1, 2)}
        chunks = {int(t.replace(tzinfo=timezone.utc).timestamp()) // 3600 // himawari.MSM_HOURS for t in hours}
        wanted = {f"{name}-{c}.om": f"{himawari.MSM}/{name}/chunk_{c}.om" for c in chunks for name in himawari.RAIN}
        folder = self.model_files({**wanted, "HSURF.om": f"{himawari.MSM}/static/HSURF.om"})
        images = []
        for t in times if folder else ():
            seen = np.load(radar[t])["rate"] if t in radar else None
            rate, wet, ground = himawari.read_rain(t, self.args.bounds, RAIN_STEP, folder, (read_grid(grid(t)), self.args.step), seen)
            path = self.args.output / f"{stamp(t)}-rain-{digest(rate.round(1).tobytes(), wet.round(1).tobytes())}.png"
            if not path.exists():
                write(path, lambda p: himawari.save_rain(p, rate, wet, ground))
            images.append((t, path))
        return images

    def cape(self, times):
        chunks = {chunk for t in times for chunk, *_ in himawari.cape_chunks(t)}
        return self.model_files({f"cape-{c}.om": f"{himawari.ECMWF}/cape/chunk_{c}.om" for c in chunks})

    def run(self, now):
        """@returns 最新の観測時刻。1つもなければNone"""
        args, step, began = self.args, self.args.step, clock.time()
        latest = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0)
        # 発達段階を調べるのに40分前まで、前後とならすのに1つ前まで要る。届くまでの遅れの分も余分に見る
        slots = [latest - EVERY * i for i in range(round(args.hours * 6) + 6 + 6)]
        grid = lambda t: self.path("grid", t)
        with ProcessPoolExecutor(args.jobs) as pool:
            waiting = {t: pool.submit(fetch, t, grid(t), args.bounds, step) for t in slots if not grid(t).exists()}
            fetched = 0
            for t, job in waiting.items():
                try:
                    fetched += job.result()
                except (OSError, KeyError, ValueError) as error:
                    print(f"注意: {t:%m-%d %H:%M} UTCの観測を読めませんでした({error!r})", flush=True)
            have = sorted(t for t in slots if grid(t).exists())
            if not have:
                return None
            newest = have[-1]
            start = newest - timedelta(hours=args.hours)
            times = [t for t in have if t >= start - EVERY]

            # 20分前と40分前がなければ、近い時刻で代える
            def past(t):
                chosen = [next((t - EVERY * n for n in lags if t - EVERY * n in have), None) for lags in ((2, 3, 1), (4, 5))]
                return [] if None in chosen else chosen

            # CAPEを読めなかったときの結果は、読めたときに作り直す
            cape = self.cape(have)
            frame = {t: self.path("storms" if cape else "rough", t, *past(t)) for t in times}
            pairs = list(zip(times, times[1:]))
            shown = [t for t in times if t >= start]
            layered = [t for t in shown if t.minute % 30 == 0 or t in (shown[0], newest)]
            steps = {*pairs, *zip(layered, layered[1:])}
            motion = {pair: self.path("motion", *pair) for pair in steps}
            jobs = [pool.submit(find_storms, frame[t], [grid(t), *map(grid, past(t))], args.bounds, step, cape) for t in times if not frame[t].exists()]
            jobs += [pool.submit(find_motion, motion[a, b], grid(a), grid(b), (b - a).seconds / 60, step) for a, b in steps if not motion[a, b].exists()]
            for job in jobs:
                job.result()

            msm = None if args.no_gpv else self.msm(layered)
            images, jobs = {}, []
            for t in shown:
                i = times.index(t)
                neighbours = [(frame[times[i - 1]], motion[times[i - 1], t], (t - times[i - 1]).seconds)] if i else []
                if i + 1 < len(times):
                    neighbours.append((frame[times[i + 1]], motion[t, times[i + 1]], -(times[i + 1] - t).seconds))
                key = digest(args.bounds, step, frame[t].name, [other.name for other, *_ in neighbours])
                name = lambda kind, mark: args.output / f"{stamp(t)}-{kind}-{mark}.png"
                storm_path = name("storms", key)
                layer_path = name("layers", digest(key, msm is not None)) if t in layered else None
                images[t] = storm_path, layer_path
                if not storm_path.exists() or (layer_path and not layer_path.exists()):
                    jobs.append(pool.submit(draw, storm_path, layer_path, t, frame[t], neighbours, grid(t), args.bounds, step, msm))
            for job in jobs:
                job.result()

        try:
            wind = self.wind(start, newest)
        except Exception as error:  # 風がなくても、空は見せられる
            print(f"注意: 風を読めませんでした({error!r})", flush=True)
            wind = []
        radar = self.nowcast(shown)
        try:
            rain = self.rain(sorted(radar) or layered, grid, radar)
        except Exception as error:
            print(f"注意: 雨と雪を読めませんでした({error!r})", flush=True)
            rain = []
        self.publish(now, shown, layered, images, motion, wind, rain, bool(radar), himawari.credit_line(msm or wind or rain, cape, radar))
        self.clean(newest, {grid(t) for t in have} | {*frame.values()} | {*motion.values()} | {*radar.values()}, {p for pair in images.values() for p in pair} | {p for _, p in wind + rain})
        delay = (now - newest).total_seconds() / 60
        print(f"{now:%H:%M:%S} UTC 最新は{newest:%m-%d %H:%M}({delay:.0f}分前)。観測{fetched}時刻を読み、画像を{len(jobs)}時刻分作った。{clock.time() - began:.0f}秒", flush=True)
        return newest

    def publish(self, now, shown, layered, images, motion, wind, rain, observed, credit):
        def entries(times, kind):
            out = []
            for i, t in enumerate(times):
                entry = {"time": f"{t:%Y-%m-%dT%H:%M:00Z}", "image": images[t][kind].name}
                if i + 1 < len(times):
                    east, south = np.load(motion[t, times[i + 1]])["motion"]
                    entry["motion"] = {
                        "width": east.shape[1], "height": east.shape[0],
                        "east": east.round(1).ravel().tolist(), "north": (-south).round(1).ravel().tolist(),
                    }
                out.append(entry)
            return out

        still = lambda items: [{"time": f"{t:%Y-%m-%dT%H:%M:00Z}", "image": path.name} for t, path in items]
        west, south, east, north = self.args.bounds
        meta = {
            "updated": f"{now:%Y-%m-%dT%H:%M:%SZ}", "west": west, "south": south, "east": east, "north": north,
            "maxHeight": himawari.MAX_HEIGHT,
            "credit": credit,
            "storms": entries(shown, 0), "layers": entries(layered, 1),
            "maxWind": himawari.MAX_WIND, "wind": still(wind),
            "maxRain": himawari.MAX_RAIN, "rain": still(rain), "rainObserved": observed,
        }
        write(self.args.output / "latest.json", lambda p: p.write_text(json.dumps(meta, separators=(",", ":")) + "\n"))

    def clean(self, newest, cached, images):
        """このプログラムが作った名前のファイルだけを消す"""
        for path in self.cache.glob("*.npz"):
            if path not in cached:
                path.unlink()
        for path in self.args.output.glob("*.png"):
            if re.fullmatch(r"\d{8}-\d{4}-(storms|layers|wind|rain)-[0-9a-f]{10}\.png", path.name) and path not in images:
                if clock.time() - path.stat().st_mtime > GRACE.total_seconds():
                    path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=float, default=3, help="さかのぼる時間")
    parser.add_argument("--output", type=Path, default=ROOT / "app/data")
    parser.add_argument("--cache", type=Path, default=ROOT / "app/cache")
    parser.add_argument("--bounds", type=float, nargs=4, default=[124, 26, 150, 46], metavar=("西", "南", "東", "北"))
    parser.add_argument("--step", type=float, default=0.02, help="積乱雲の格子間隔(度)。ほかの雲はこの2倍")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 4), help="並行して動かす数")
    parser.add_argument("--no-gpv", action="store_true", help="隠れた下層雲を、GPVを使わず周囲の観測だけで補う")
    parser.add_argument("--watch", action="store_true", help="動かし続ける")
    parser.add_argument("--now", type=datetime.fromisoformat, help="この時刻(UTC)に実行したことにする。確認用")
    args = parser.parse_args()
    updater = Updater(args)
    utc = lambda: args.now or datetime.now(timezone.utc).replace(tzinfo=None)
    if not args.watch:
        sys.exit(0 if updater.run(utc()) else "観測が見つかりません")
    while True:
        newest = None
        try:
            newest = updater.run(utc())
        except Exception:  # 1回の失敗では止めない。次の回でやり直す
            traceback.print_exc()
        # 次の観測が届きそうな時刻まで待つ。過ぎていれば1分ごとに見る
        due = (newest + EVERY + timedelta(minutes=18) - utc()).total_seconds() if newest else 0
        clock.sleep(min(max(due, 60), 600))


if __name__ == "__main__":
    main()
