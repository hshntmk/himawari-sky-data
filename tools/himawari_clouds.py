"""ひまわりの雲プロダクトを、雲の描画に使う格子にする。

    pip install h5py numpy omfiles pillow scipy
    python tools/himawari_clouds.py 2026-07-24T07:00 出力先 [--bounds 西 南 東 北]

時刻はUTCで、10分刻み。NOAAがAWSで公開しているファイル(登録不要)を使う。1時刻で約900MBあるが、
HTTPのRangeで必要な範囲だけを読む。積乱雲の発達段階を調べるため、20分前と40分前も読む(--no-stageで省ける)。

上の雲に隠れた下層雲は、気象庁の数値予報GPV(MSM)の雲量で補う。Open-MeteoがAWSで公開している
変換済みのデータ(CC BY 4.0、登録不要)を使い、雲量1つにつき約16MBを読む。--no-gpvで省ける。

前線などの厚い雲を積乱雲と取り違えないよう、大気の不安定さ(CAPE)も見る。ECMWFの予報を、同じく
Open-MeteoのAWSから読む(CC BY 4.0、約20〜40MB)。--no-capeで省ける。

出力(行は北から南、緯度経度の等間隔):
  <出力先>-storms.png  積乱雲。上半分はR=雲頂高度(0〜20km) G=積乱雲の芯(縁で0.5、中心ほど1) B=雲頂付近の雲の濃さ、
                       下半分は発達段階(0=発達期 0.5=成熟期 1=衰弱期)
  <出力先>-layers.png  下層・中層・上層の雲。上から順に、RGB=各層の雲量、RGB=各層の雲頂高度(0〜20km)、
                       下層の雲頂のばらつき(標準偏差、0〜2km)
  <出力先>.json        範囲、時刻、出典

複数の時刻をつなげるときは、最後の時刻を--untilで指定する:

    python tools/himawari_clouds.py 2026-07-24T05:30 出力先 --until 2026-07-24T08:30

積乱雲は10分ごと(--every)、ほかの雲は30分ごと(--layers-every)に、<出力先>-HHMM-storms.png の形で書き出す。
<出力先>.json には、各時刻の画像の名前と、次の時刻までの雲の動きが入る。
"""
import argparse
import gzip
import io
import json
import re
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

BUCKETS = ["https://noaa-himawari9.s3.amazonaws.com/", "https://noaa-himawari8.s3.amazonaws.com/"]
# CloudType
OPAQUE_ICE, OVERLAP, OVERSHOOTING = 5, 7, 8
# 層の境目(m)。気圧で約680hPaと約440hPa(ISCCPの区分)
LOW_TOP, MID_TOP = 3200, 7000
MAX_HEIGHT, MAX_SPREAD = 20000, 2000

MSM = "https://openmeteo.s3.amazonaws.com/data/jma_msm"
MSM_HOURS = 114  # 1ファイルに入っている時間数
WIND = "wind_u_component_10m", "wind_v_component_10m"
MAX_WIND = 40  # 風の画像の値255が表す速さ(m/s)。0は逆向きの同じ速さ
RAIN = "precipitation", "temperature_2m", "relative_humidity_2m"
MAX_RAIN = 100  # 降水の画像の赤の値255が表す強さ(mm/h)。値は平方根で詰める

# 気象庁の高解像度降水ナウキャスト。直近3時間の観測が5分ごとにある
NOWCAST = "https://www.jma.go.jp/bosai/jmatile/data/nowc"
NOWCAST_ZOOM = 6  # 1画素が約2km
# 色と、それが表す強さ(mm/h)。幅のある区分なので、その中ほどの値にする
NOWCAST_COLORS = {
    (242, 242, 255): 0.5, (160, 210, 255): 2.2, (33, 140, 255): 7, (0, 65, 255): 14,
    (250, 245, 0): 24, (255, 153, 0): 39, (255, 40, 0): 63, (180, 0, 104): 90,
}

MSM_SOUTH, MSM_WEST, MSM_DLAT, MSM_DLON = 22.4, 120.0, 0.05, 0.0625

ECMWF = "https://openmeteo.s3.amazonaws.com/data/ecmwf_ifs025"
ECMWF_STEPS = 104  # 1ファイルに入っている時刻の数。3時間ごと
# 積乱雲が育つとみなすCAPEの下限(J/kg)。2025年1〜8月の地上の実況と比べて決めた。READMEの「積乱雲の判定」を参照
MIN_CAPE = 200
# ひと続きの厚い雲の一部だけが不安定なとき、その部分を芯とみなすCAPEの下限
LOCAL_CAPE = 400


class RangeFile(io.RawIOBase):
    """HTTPで必要なブロックだけを読むファイル"""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.cache, self.pos = url, block, {}, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30)
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        i, start = divmod(self.pos, self.block)
        if i not in self.cache:
            a = i * self.block
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{min(a + self.block, self.size) - 1}"})
            self.cache[i] = urllib.request.urlopen(request, timeout=60).read()
        data = self.cache[i][start : start + len(buffer)]
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def find(time):
    prefix = f"AHI-L2-FLDK-Clouds/{time:%Y/%m/%d/%H%M}/"
    for bucket in BUCKETS:
        with urllib.request.urlopen(f"{bucket}?list-type=2&prefix={prefix}", timeout=30) as response:
            keys = re.findall("<Key>(.*?)</Key>", response.read().decode())
        files = {name: bucket + key for key in keys for name in ("CHGT", "CPHS") if f"AHI-{name}_" in key}
        if len(files) == 2:
            return files
    raise SystemExit(f"{time:%Y-%m-%d %H:%M} UTC の雲プロダクトが見つかりません")


def window(file, bounds):
    """範囲を覆う行と列を、静止衛星の投影の式で求める。緯度経度の格子を全部読まずに済む。"""
    rows, cols = file["Latitude"].shape
    west, south, east, north = bounds
    lon0, height, a, b = np.radians(140.7), 42164000.0, 6378137.0, 6356752.3
    lon, lat = np.meshgrid(np.radians(np.linspace(west, east, 30)), np.radians(np.linspace(south, north, 30)))
    c = np.arctan((b / a) ** 2 * np.tan(lat))
    r = b / np.sqrt(1 - (1 - (b / a) ** 2) * np.cos(c) ** 2)
    v = (height - r * np.cos(c) * np.cos(lon - lon0), -r * np.cos(c) * np.sin(lon - lon0), r * np.sin(c))
    ax = np.arcsin(-v[1] / np.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2))
    ay = np.arctan(v[2] / v[0])
    step = 2 * 0.1535 / rows  # 全球の画像は、視角で約±0.1535radの範囲を等間隔に写す
    col = ax / step + cols / 2
    row = -ay / step + rows / 2
    pad = 40  # 視差の分の余裕
    return np.s_[max(int(row.min()) - pad, 0) : int(row.max()) + pad, max(int(col.min()) - pad, 0) : int(col.max()) + pad]


def read(files, bounds):
    height, phase = (h5py.File(io.BufferedReader(RangeFile(files[n]), 1 << 16), "r") for n in ("CHGT", "CPHS"))
    s = window(height, bounds)
    fields = {n: height[n][s] for n in ("Latitude", "Longitude", "Latitude_Pc", "Longitude_Pc", "CldTopHght", "CldOptDpth")}
    fields["CloudType"] = phase["CloudType"][s]
    return fields


def regrid(f, bounds, step):
    """視差を直した位置で、緯度経度の格子に最近傍で並べ直す"""
    west, south, east, north = bounds
    shape = round((north - south) / step), round((east - west) / step)
    lat = np.where(f["Latitude_Pc"] > -90, f["Latitude_Pc"], f["Latitude"])
    lon = np.where(f["Longitude_Pc"] > -900, f["Longitude_Pc"], f["Longitude"])
    row, col = np.floor((north - lat) / step).astype(int), np.floor((lon - west) / step).astype(int)
    inside = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    order = np.argsort(f["CldTopHght"][inside])  # 高い雲ほど手前にあるので後から書く
    index = row[inside][order], col[inside][order]
    filled = np.zeros(shape, bool)
    filled[index] = True
    nearest = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
    out = {}
    for name in ("CldTopHght", "CldOptDpth", "CloudType"):
        grid = np.zeros(shape, np.float32)
        grid[index] = f[name][inside][order]
        out[name] = grid[tuple(nearest)]
    return out


def download(url, path):
    with urllib.request.urlopen(url, timeout=60) as response:
        Path(path).write_bytes(response.read())


def msm_fields(names, time, bounds, step, folder=None):
    """MSMの値を、時刻と位置を合わせて補間する。MSMの範囲外はNaN。folderにファイルがあれば、それを読む"""
    from omfiles import OmFileReader

    hour = time.replace(minute=0)
    part = time.minute / 60
    moments = [(hour, 1 - part)] + ([(hour + timedelta(hours=1), part)] if part else [])
    west, south, east, north = bounds
    lat = north - (np.arange(round((north - south) / step)) + 0.5) * step
    lon = west + (np.arange(round((east - west) / step)) + 0.5) * step
    at = np.meshgrid((lat - MSM_SOUTH) / MSM_DLAT, (lon - MSM_WEST) / MSM_DLON, indexing="ij")
    result = []
    for name in names:
        total = 0
        for moment, weight in moments:
            chunk, index = divmod(int(moment.replace(tzinfo=timezone.utc).timestamp()) // 3600, MSM_HOURS)
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(folder or temporary) / f"{name}-{chunk}.om"
                if not path.exists():
                    download(f"{MSM}/{name}/chunk_{chunk}.om", path)
                total = total + weight * OmFileReader(str(path))[:, :, index]  # 行は南から北
        result.append(ndimage.map_coordinates(total, at, order=1, cval=np.nan))
    return result


def read_msm(time, bounds, step, folder=None):
    """MSMの下層と中層の雲量(0〜1)"""
    return [v / 100 for v in msm_fields(("cloud_cover_low", "cloud_cover_mid"), time, bounds, step, folder)]


def read_wind(time, bounds, step, folder=None):
    """MSMの地上10mの風(m/s)。東向きと北向きの成分"""
    return msm_fields(WIND, time, bounds, step, folder)


def wet_bulb(temperature, humidity):
    """湿球温度(℃)。雨と雪の境目は、気温よりこちらによく従う。Stull (2011) の近似式"""
    t, h = temperature, np.clip(humidity, 5, 99)
    return t * np.arctan(0.151977 * np.sqrt(h + 8.313659)) + np.arctan(t + h) - np.arctan(h - 1.676331) + 0.00391838 * h**1.5 * np.arctan(0.023101 * h) - 4.686035


def read_rain(time, bounds, step, folder, observed=None, radar=None):
    """MSMの降水の強さ(mm/h)、地上の湿球温度(℃)、モデルの地面の標高(m)。

    observedに(ひまわりの観測, その格子間隔)を渡すと、雲のない所の降水を消す。
    radarにread_nowcastの結果を渡すと、その範囲ではレーダーの観測に置き換える。
    """
    from omfiles import OmFileReader

    # 降水量は、その時刻までの1時間の合計。30分前の強さとみなす
    rate, *_ = msm_fields(RAIN[:1], time + timedelta(minutes=30), bounds, step, folder)
    temperature, humidity = msm_fields(RAIN[1:], time, bounds, step, folder)
    west, south, east, north = bounds
    lat = north - (np.arange(rate.shape[0]) + 0.5) * step
    lon = west + (np.arange(rate.shape[1]) + 0.5) * step
    at = np.meshgrid((lat - MSM_SOUTH) / MSM_DLAT, (lon - MSM_WEST) / MSM_DLON, indexing="ij")
    ground = ndimage.map_coordinates(OmFileReader(str(Path(folder) / "HSURF.om"))[:], at, order=1, mode="nearest")
    rate = np.nan_to_num(rate)
    if observed:
        g, fine = observed
        at = np.meshgrid((np.arange(rate.shape[0]) + 0.5) * step / fine - 0.5, (np.arange(rate.shape[1]) + 0.5) * step / fine - 0.5, indexing="ij")
        blur = lambda v, km: ndimage.map_coordinates(ndimage.gaussian_filter(v.astype(np.float32), km / (fine * 111)), at, order=1, mode="nearest")
        cloudy = blur(g["CldTopHght"] > 1000, 6)
        rate = rate * np.clip((cloudy - 0.3) / 0.4, 0, 1)
    if radar is not None:
        # 観測の範囲の縁で雨が途切れないよう、外側へ約60kmかけて予報に移る
        outside, nearest = ndimage.distance_transform_edt(np.isnan(radar), return_indices=True)
        weight = np.clip(1 - outside * step * 111 / 60, 0, 1)
        rate = rate + (radar[tuple(nearest)] - rate) * weight
    return np.where(rate < 0.1, 0, rate), wet_bulb(temperature, humidity), np.maximum(ground, 0)


def read_nowcast(time, bounds, step):
    """レーダーなどで観測した降水の強さ(mm/h)。観測の範囲外はNaN。その時刻のデータがなければOSError"""
    west, south, east, north = bounds
    size = 256 * 2**NOWCAST_ZOOM
    column = lambda lon: (lon + 180) / 360 * size
    row = lambda lat: (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * size
    moment = f"{time:%Y%m%d%H%M%S}"
    root = f"{NOWCAST}/{moment}/none/{moment}/surf"

    def get(path):
        with urllib.request.urlopen(f"{root}/{path}", timeout=30) as response:
            data = response.read()
        return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data

    x0, x1, y0, y1 = int(column(west)) // 256, int(column(east)) // 256, int(row(north)) // 256, int(row(south)) // 256
    tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    with ThreadPoolExecutor(4) as pool:
        blank = pool.submit(get, "hrpns_nd/data.geojson")
        images = list(pool.map(lambda tile: get(f"hrpns/{NOWCAST_ZOOM}/{tile[0]}/{tile[1]}.png"), tiles))
    canvas = Image.new("RGBA", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    for (x, y), data in zip(tiles, images):
        canvas.paste(Image.open(io.BytesIO(data)).convert("RGBA"), ((x - x0) * 256, (y - y0) * 256))
    pixels = np.asarray(canvas)
    wet = pixels[..., 3] > 0
    rate, known = np.zeros(wet.shape, np.float32), ~wet
    for color, value in NOWCAST_COLORS.items():
        match = wet & (pixels[..., :3] == color).all(-1)
        rate[match] = value
        known |= match
    if not known.all():
        raise ValueError("ナウキャストに知らない色があります")

    # 降っていない所も範囲外も、タイルでは透明になる。範囲外は別の多角形で配られる
    height, width = round((north - south) / step), round((east - west) / step)
    mask = Image.new("L", (width, height))
    draw = ImageDraw.Draw(mask)
    for feature in json.loads(blank.result())["features"]:
        shape = feature["geometry"]
        for polygon in shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]:
            for i, ring in enumerate(polygon):
                draw.polygon([((p[0] - west) / step - 0.5, (north - p[1]) / step - 0.5) for p in ring], fill=0 if i else 255)
    lat = north - (np.arange(height) + 0.5) * step
    lon = west + (np.arange(width) + 0.5) * step
    at = np.meshgrid(row(lat) - y0 * 256 - 0.5, column(lon) - x0 * 256 - 0.5, indexing="ij")
    # 格子の1マスの平均。区分の段差もならされる
    smooth = ndimage.gaussian_filter(rate, 0.45 * step / 360 * size)
    return np.where(np.asarray(mask) > 0, np.nan, ndimage.map_coordinates(smooth, at, order=1, mode="nearest"))


def cape_chunks(time):
    """timeの前後の、[(ファイルの番号, その中の位置, 重み)]"""
    step, rest = divmod(time.replace(tzinfo=timezone.utc).timestamp() / 3600, 3)
    return [(*divmod(int(step) + n, ECMWF_STEPS), w) for n, w in ((0, 1 - rest / 3), (1, rest / 3)) if w]


def read_cape(time, bounds, step, folder):
    """CAPE(J/kg)を同じ格子に補間する。予報の位置のずれを見込んで、周囲約75kmの最大をとる"""
    from omfiles import OmFileReader

    west, south, east, north = bounds
    # 0.25度の全球の格子。南極と西経180度から始まる
    y0, y1 = max(int((south + 90) * 4) - 5, 0), min(int((north + 90) * 4) + 6, 721)
    x0, x1 = max(int((west + 180) * 4) - 5, 0), min(int((east + 180) * 4) + 6, 1440)
    near = np.hypot(*np.mgrid[-3:4, -3:4]) < 3.3
    total = 0
    for chunk, index, weight in cape_chunks(time):
        path = Path(folder) / f"cape-{chunk}.om"
        if not path.exists():
            download(f"{ECMWF}/cape/chunk_{chunk}.om", path)
        reader = OmFileReader(str(path))
        if len(reader.shape) == 3:
            box = reader[y0:y1, x0:x1, index]
        else:  # 古いファイルは、緯度と経度が1つの軸に並ぶ
            box = np.stack([reader[y * 1440 + x0 : y * 1440 + x1, index] for y in range(y0, y1)])
        total = total + weight * ndimage.maximum_filter(np.nan_to_num(box), footprint=near, mode="nearest")
    lat = north - (np.arange(round((north - south) / step)) + 0.5) * step
    lon = west + (np.arange(round((east - west) / step)) + 0.5) * step
    at = np.meshgrid((lat + 90) * 4 - y0, (lon + 180) * 4 - x0, indexing="ij")
    return ndimage.map_coordinates(total.astype(np.float32), at, order=1, mode="nearest")


def fill_low(low, seen, gpv_low, km):
    """見えない所の下層雲量。縁では周囲の観測に、奥ではGPVに合わせる。

    見えている所を隠して比べると、縁から25kmほどまでは周囲の観測、奥はGPVのほうが当たる。
    GPVは周囲の観測との差をならして足し、位置や量の偏りを直してから使う。
    """
    soft = lambda v, km_: ndimage.gaussian_filter(np.asarray(v, np.float32), km_ / km)
    near = soft(low * seen, 25) / np.maximum(soft(seen, 25), 1e-3)
    if gpv_low is None:
        return near
    known = np.isfinite(gpv_low)
    gpv = np.nan_to_num(gpv_low)
    both = seen & known
    # 近くに観測がない所では補正を0に近づける
    bias = soft((low - gpv) * both, 60) / (soft(both, 60) + 0.02)
    edge = np.exp(-ndimage.distance_transform_edt(~seen) * km / 25)
    return np.where(known, near * edge + np.clip(gpv + bias, 0, 1) * (1 - edge), near)


def mostly(label, field):
    """番号ごとに、fieldが真の所が半分以上かを調べる"""
    count = label.max()
    if not count:
        return np.zeros(label.shape, bool)
    return np.concatenate([[False], np.nan_to_num(ndimage.mean(field, label, range(1, count + 1))) >= 0.5])[label]


def lumps(g, km):
    """雲を、濃く高い所を中心に、谷で分ける"""
    solid = np.clip(g["CldOptDpth"], 0, 8) + np.maximum(g["CldTopHght"], 0) / 1500
    solid = ndimage.gaussian_filter(solid, 8 / km)
    peak, _ = ndimage.label(solid == ndimage.maximum_filter(solid, round(16 / km) | 1), np.ones((3, 3)))
    depth = (solid.max() - solid) / max(solid.max(), 1e-3) * 65000
    return ndimage.watershed_ift(depth.astype(np.uint16), peak.astype(np.int32), np.ones((3, 3)))


def unstable(g, mask, km):
    """maskのうち、積乱雲が育つほど大気が不安定な所。CAPEがなければ、すべて。

    CAPEの境目で雲を切ると、雲と関係のない形に切り落とされる。ひと続きの雲ごと、または谷で分けたかたまりごとに決める。
    """
    if "CAPE" not in g or not mask.any():
        return mask
    label, _ = ndimage.label(mask, np.ones((3, 3)))
    whole = mostly(label, g["CAPE"] >= MIN_CAPE)
    return mask & (whole | mostly(np.where(mask, lumps(g, km), 0), g["CAPE"] >= LOCAL_CAPE))


def find_cores(g, km):
    """発達した積乱雲の芯"""
    height, depth = np.maximum(g["CldTopHght"], 0), np.clip(g["CldOptDpth"], 0, None)
    opaque = np.isin(g["CloudType"], (OPAQUE_ICE, OVERSHOOTING)) & (height > 8500)
    # 赤外では濃い雲の光学的厚さが8前後で頭打ちになる。6を超える所を発達した芯とみなす
    seed = opaque & (depth > 6.0)
    seed = ndimage.binary_opening(seed) | (opaque & (depth > 7.5))
    core = unstable(g, opaque & (depth > 4.6) & (ndimage.distance_transform_edt(~seed) * km < 12), km)
    label, count = ndimage.label(core, np.ones((3, 3)))
    area = np.concatenate([[0], ndimage.sum(core, label, range(1, count + 1))]) * km**2
    return core & (area[label] > 40)  # 数画素だけのものは雲の縁の誤判定が多い


def split(mask, km):
    """つながった領域ごとに番号を振る。大きなものは約60km四方に分ける"""
    label, count = ndimage.label(mask, np.ones((3, 3)))
    size = np.concatenate([[0], ndimage.sum(mask, label, range(1, count + 1))]) * km**2
    cell = round(60 / km)
    y, x = np.indices(mask.shape) // cell
    block = np.where(size[label] > 5000, 1 + y * (x.max() + 1) + x, 0)
    _, label = np.unique(np.stack([label, block], -1).reshape(-1, 2) * (mask.reshape(-1, 1)), axis=0, return_inverse=True)
    return label.reshape(mask.shape)


def displacement(before, after, box, km, reach=30):
    """雲の移動を直すため、afterのboxに最もよく合うbeforeの位置のずれ(行, 列)を求める"""
    part = after[box]
    best = (np.inf, 0, 0)

    def search(centre, radius, stride):
        nonlocal best
        for dy in range(centre[0] - radius, centre[0] + radius + 1, stride):
            for dx in range(centre[1] - radius, centre[1] + radius + 1, stride):
                y, x = box[0].start + dy, box[1].start + dx
                if y < 0 or x < 0 or y + part.shape[0] > before.shape[0] or x + part.shape[1] > before.shape[1]:
                    continue
                error = np.abs(before[y : y + part.shape[0], x : x + part.shape[1]] - part).mean() + 9 * km * np.hypot(dy, dx)
                if error < best[0]:
                    best = (error, dy, dx)

    search((0, 0), round(reach / km), 3)
    search(best[1:], 2, 1)
    return best[1:]


def life_stage(g, past, core, km):
    """積乱雲の発達段階(0=発達期, 0.5=成熟期, 1=衰弱期)を、20分前と40分前との違いから推定する。

    芯として見つかったものに加えて、雲頂が急に伸びている小さな雲(発達期)と、
    芯だったがそうでなくなった雲(衰弱期)も積乱雲に含める。戻り値は、芯の範囲と段階。
    """
    heights = lambda f: np.maximum(f["CldTopHght"], 0)
    icy = lambda f: (f["CldTopHght"] > 8000) & (f["CldOptDpth"] > 0.8)
    smooth = lambda f: ndimage.gaussian_filter(heights(f), 3 / km)
    ramp = lambda v, a, b: float(np.clip((v - a) / (b - a), 0, 1))
    height, depth = heights(g), np.clip(g["CldOptDpth"], 0, None)
    smoothed, before = smooth(g), [(heights(f), smooth(f), find_cores(f, km), icy(f)) for f in past]
    ice = icy(g)
    shape = height.shape
    pad = round(18 / km)
    widen = lambda box, n: tuple(slice(max(s.start - n, 0), min(s.stop + n, limit)) for s, limit in zip(box, shape))

    def moved(mask, box, shift):
        """boxの中のmaskを、過去の位置へずらす"""
        out = np.zeros(shape, bool)
        y, x = np.nonzero(mask[box])
        y, x = y + box[0].start + shift[0], x + box[1].start + shift[1]
        ok = (y >= 0) & (y < shape[0]) & (x >= 0) & (x < shape[1])
        out[y[ok], x[ok]] = True
        return out

    stage = np.full(shape, 0.5, np.float32)
    # 1. 今の芯: 雲頂の伸びと、芯やまわりの氷の雲の広さの変化。
    # 前後の時刻で確かめると、1つの変化だけより3つの平均のほうが、その後の芯の縮み方によく合う
    label = split(core, km)
    for i, box in enumerate(ndimage.find_objects(label), 1):
        if box is None:
            continue
        box = widen(box, pad // 2)
        mask = label == i
        near = ndimage.binary_dilation(mask[box], iterations=2)
        now, area = np.percentile(height[box][near], 90), mask.sum()
        wide = ndimage.binary_dilation(mask, iterations=round(20 / km))
        rise, shrink, spread = [], [], []
        for old_height, old_smooth, old_core, old_ice in before:
            shift = displacement(old_smooth, smoothed, box, km)
            there = moved(ndimage.binary_dilation(mask, iterations=2), box, shift)
            if not there.any():
                continue
            rise.append(now - np.percentile(old_height[there], 90))
            around = moved(wide, widen(box, round(20 / km)), shift)
            shrink.append((old_core & around).sum() / max((core & wide).sum(), area) - 1)
            spread.append(old_ice[around].mean() - ice[wide].mean() if around.any() else 0)
        if len(rise) < 2:
            continue
        growing = max(ramp(rise[0], 400, 2500), ramp(rise[1], 800, 5000))
        # 雲頂が圏界面の近くまで届いていれば、かなとこ雲が広がり始めている
        growing *= 1 - 0.55 * ramp(now, 9500, 12500)
        fading = (ramp(-rise[1], 0, 1000) + ramp(shrink[1], 0, 1) + ramp(spread[1], 0, 0.25)) / 3
        stage[mask] = 0.5 - 0.5 * growing + 0.4 * ramp(fading, 0, 0.6) * (growing == 0)

    # 2. 発達期: 濃く、20分前と40分前には同じ高さの雲が近くになかった小さな塔。薄い巻雲は種類で除く
    tower = (height > 4500) & (depth > 2.5) & np.isin(g["CloudType"], (2, 3, 4, OPAQUE_ICE, OVERSHOOTING))
    tower &= ~ndimage.binary_dilation(core, iterations=round(8 / km))
    label, count = ndimage.label(ndimage.binary_opening(tower))
    young = np.zeros(shape, bool)
    for i, box in enumerate(ndimage.find_objects(label), 1):
        mask = label[box] == i
        area = mask.sum() * km**2
        if not 25 < area < 1200 or ("CAPE" in g and np.median(g["CAPE"][box][mask]) < MIN_CAPE):
            continue
        now = np.percentile(height[box][mask], 80)
        old = [np.percentile(h[widen(box, round(reach / km))], 97) for (h, *_), reach in zip(before, (12, 20))]
        if now - old[0] > 700 and now - old[1] > 1500:
            young[box] |= mask
            stage[box][mask] = 0.5 * ramp(now, 8000, 13000)

    # 3. 衰弱期: 過去に芯だった所のうち、今は芯がなく、薄くなった氷の雲が残っている所
    old_storm = np.zeros(shape, bool)
    remains = (height > 8000) & (depth > 1.0) & ~ndimage.binary_dilation(core, iterations=round(6 / km))
    for _, old_smooth, old_core, _ in before:
        label = split(old_core, km)
        for i, box in enumerate(ndimage.find_objects(label), 1):
            if box is None:
                continue
            shift = displacement(smoothed, old_smooth, widen(box, pad // 2), km)
            now = moved(label == i, box, shift) & remains
            # まだ厚い所は、しきい値の近くで揺れているだけで、芯に戻ることが多い
            if now.sum() * km**2 > 60 and depth[now].mean() < 3:
                old_storm |= now
    old_storm &= ~young
    stage[old_storm] = 1
    return core | young | old_storm, stage


def storms(g, step, past=()):
    """積乱雲の芯と、そこからつながる高い雲を選ぶ。pastは20分前と40分前の観測"""
    km = step * 111
    height, depth = np.maximum(g["CldTopHght"], 0), np.clip(g["CldOptDpth"], 0, None)
    core = find_cores(g, km)
    stage = np.full(core.shape, 0.5, np.float32)
    if past:
        core, stage = life_stage(g, past, core, km)
    if not core.any():
        return (np.zeros(core.shape),) * 3 + (core, stage)
    label, count = ndimage.label(core, np.ones((3, 3)))
    area = np.concatenate([[0], ndimage.sum(core, label, range(1, count + 1))]) * km**2
    # かなとこ雲が広がる距離は、芯の大きさに応じて決める
    nearest = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    spread = np.minimum(15 + 1.3 * np.sqrt(area[label[tuple(nearest)]]), 90)
    # かなとこ雲: 芯とつながり、近くにある高い雲
    high = (height > 8000) & (depth > 0.8)
    label, _ = ndimage.label(high, np.ones((3, 3)))
    connected = np.isin(label, np.setdiff1d(np.unique(label[core]), 0))
    distance = ndimage.distance_transform_edt(~core) * km
    reach = np.clip(2 * (1 - distance / spread), 0, 1)
    anvil = np.where(connected, np.clip(depth / 5, 0, 1) * reach, 0)

    # 芯の縁からの距離を値にする。描画側は、しきい値を変えるだけで塔を細くも太くもできる
    label, count = ndimage.label(core, np.ones((3, 3)))
    inner = ndimage.distance_transform_edt(core) * km
    radius = np.concatenate([[0], ndimage.maximum(inner, label, range(1, count + 1))])
    radius = np.clip(radius[label[tuple(nearest)]], 3, 9)
    tower = np.clip(0.5 + 0.5 * (inner - distance) / radius, 0, 1)

    # 格子の端で雲が垂直に切り落とされないよう、約50kmかけて細らせる
    border = ndimage.distance_transform_edt(np.pad(np.ones(core.shape, bool), 1))[1:-1, 1:-1] * km
    taper = np.clip((border - 5) / 50, 0, 1)
    tower, anvil = tower * taper, np.maximum(anvil, core) * taper

    # 画素の段差をならす。高さは雲のある画素だけで平均する
    soft = lambda v, km_: ndimage.gaussian_filter(v.astype(np.float32), km_ / km)
    weight = (anvil > 0) | core
    top = soft(height * weight, 2.5) / np.maximum(soft(weight, 2.5), 1e-3)
    # 段階は最も近い芯の値を広げ、境目をなめらかにつなぐ
    stage = soft(stage[tuple(nearest)], 4)
    return top * (soft(weight, 2.5) > 0.002), soft(tower, 1.2), soft(anvil, 1.8), core, stage


def motion_field(before, after, km, minutes, cell=1.0, step=0.02):
    """beforeからafterまでの、高い雲の移動。cell度ごとの速度(m/s)を、[東向き, 南向き]の順で返す

    格子点のまわりで最もよく合うずれを探し、雲の凹凸が多い所ほど重くして、周囲とならす。
    """
    high = [ndimage.gaussian_filter(np.where(f["CldTopHght"] > 6000, f["CldTopHght"], 0), 3 / km) for f in (before, after)]
    size, half = round(cell / step), round(90 / km)
    shape = high[0].shape
    rows, cols = shape[0] // size, shape[1] // size
    found, weight = np.zeros((2, rows, cols)), np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            y, x = int((r + 0.5) * size), int((c + 0.5) * size)
            box = np.s_[max(y - half, 0) : min(y + half, shape[0]), max(x - half, 0) : min(x + half, shape[1])]
            weight[r, c] = high[1][box].std()
            if weight[r, c] > 300:
                dy, dx = displacement(*high, box, km, reach=minutes * 60 * 0.045)  # 45m/sまで探す
                found[:, r, c] = -dx, -dy
    weight = np.where(weight > 300, weight, 0)
    # まわりとかけ離れたものは、別の雲と取り違えている
    middle = np.stack([ndimage.median_filter(v, 3) for v in found])
    weight = weight * (np.hypot(*(found - middle)) * km < 5)
    soft = lambda v: ndimage.gaussian_filter(v, 1.2, mode="nearest")
    speed = 1000 * km / (minutes * 60)  # 1画素の動きが何m/sか
    return np.stack([soft(v * weight) / (soft(weight) + 1e-3) for v in found]) * speed


def warp(values, motion, seconds, km):
    """motion(m/s)でseconds秒だけ動かした格子"""
    shape = values.shape
    y, x = np.indices(shape, dtype=np.float32)
    at = (y + 0.5) * motion.shape[1] / shape[0] - 0.5, (x + 0.5) * motion.shape[2] / shape[1] - 0.5
    east, south = (ndimage.map_coordinates(v * seconds / 1000 / km, at, order=1, mode="nearest") for v in motion)
    return ndimage.map_coordinates(values, (y - south, x - east), order=1, mode="nearest")


def settle(frame, neighbours, km):
    """時刻ごとの判定の揺れを、雲の動きに沿って前後の時刻とならす。

    frameは(top, core, anvil, stage)。neighboursは(前か後のframe, その間の動き, frameまでの秒数)の並びで、後の時刻の秒数は負にする
    """
    parts = [(2, frame)] + [(1, [warp(v, motion, seconds, km) for v in other]) for other, motion, seconds in neighbours]
    total = sum(w for w, _ in parts)
    mean = lambda n: sum(w * f[n] for w, f in parts) / total
    # 雲頂と段階は、雲のある時刻だけで平均する
    presence = [w * (np.maximum(f[1], f[2]) + 1e-4) for w, f in parts]
    seen = lambda n: sum(p * f[n] for p, (_, f) in zip(presence, parts)) / sum(presence)
    return seen(0), mean(1), mean(2), seen(3)


def layers(g, anvil, step, gpv=None):
    """下層・中層・上層の雲量と雲頂高度、下層の雲頂のばらつき。衛星から見えない所は、GPVの雲量(下層, 中層)などから推定する"""
    km = step * 111
    soft = lambda v, km_: ndimage.gaussian_filter(np.asarray(v, np.float32), km_ / km)
    height, depth, kind = g["CldTopHght"], np.clip(g["CldOptDpth"], 0, None), g["CloudType"]
    cloudy = kind >= 2
    known = height > 0
    high = cloudy & known & (height >= MID_TOP)
    mid = cloudy & known & (height >= LOW_TOP) & ~high
    low = cloudy & ~high & ~mid  # 高さを求められなかった雲は、ほとんどが水雲なので下層に入れる

    # 薄い雲ほど雲量を小さくする
    opacity = 1 - np.exp(-depth)
    storm = np.clip(anvil * 2.5, 0, 1)  # 積乱雲とかなとこ雲は別に描く
    high_amount = high * opacity * (1 - storm)
    # 不透明な氷の雲(前線や台風など)は、下まで厚みがあるとみなす
    deep = high & (kind == OPAQUE_ICE)
    mid_amount = np.maximum(mid * np.clip(opacity * 1.1, 0, 1), deep * 0.8) * (1 - storm)
    # 「重なりあり」の所には、上層雲の下に雲があることまで観測でわかる。それが下層か中層かはGPVの比で決める
    overlap = high & (kind == OVERLAP)
    below = np.ones(kind.shape, np.float32)
    if gpv is not None:
        gpv_low, gpv_mid = (np.nan_to_num(v) for v in gpv)
        most = np.maximum(gpv_low, gpv_mid)
        clear = most < 0.05  # GPVにはどちらもない(範囲外を含む)
        below = np.where(clear, 1, gpv_low / np.maximum(most, 0.05))
        mid_amount = np.maximum(mid_amount, overlap * np.where(clear, 0, gpv_mid / np.maximum(most, 0.05)) * (1 - storm))
    # 厚い雲の下は衛星から見えない
    hidden = ((high | mid) & (depth > 1.5) | deep) & ~overlap
    seen = ~hidden & ~overlap & ~mid & ~high
    guess = fill_low(low.astype(np.float32), seen, None if gpv is None else gpv[0], km)
    low_amount = np.where(hidden, guess, np.where(overlap, below, low))

    def tops(mask, fallback):
        """その層の雲がある所の雲頂を、周囲へなめらかに広げる"""
        near, wide = soft(mask, 18), soft(mask, 80)
        value = np.where(mask, height, 0)
        fill = (soft(value, 80) + fallback * 0.01) / (wide + 0.01)
        return (soft(value, 18) + fill * 0.05) / (near + 0.05)

    def spread(mask):
        """半径約12kmの中での、雲頂の標準偏差。薄い雲は高さの誤差が大きいので軽く数える"""
        weight = mask * opacity
        near = soft(weight, 12)
        around = soft(np.where(mask, height, 0) * weight, 12) / np.maximum(near, 1e-3)
        square = np.where(mask, (height - around) ** 2, 0) * weight
        # 雲のない所や見えない所は、広い範囲の値で埋める
        value = (soft(square, 12) + 0.05 * (soft(square, 80) + 400**2 * 0.01) / (soft(weight, 80) + 0.01)) / (near + 0.05)
        return np.sqrt(value)

    amounts = [soft(v, 3.5) for v in (low_amount, mid_amount, high_amount)]
    heights = [tops(low & known, 1800), tops(mid, 5000), tops(high & (storm < 0.1), 10000)]
    return np.stack(amounts, -1), np.stack(heights, -1), spread(low & known)


def save(path, image):
    Image.fromarray((np.clip(image, 0, 1) * 255).round().astype(np.uint8)).save(path, optimize=True)


def save_storms(path, top, core, anvil, stage):
    save(path, np.concatenate([np.stack([top / MAX_HEIGHT, core, anvil], -1), np.stack([stage] * 3, -1)]))


def save_layers(path, amounts, tops, spread):
    half = lambda v: v[: v.shape[0] // 2 * 2, : v.shape[1] // 2 * 2].reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2, -1).mean((1, 3))
    save(path, np.concatenate([half(amounts), half(tops) / MAX_HEIGHT, half(np.stack([spread / MAX_SPREAD] * 3, -1))]))


def save_wind(path, east, north):
    """赤が東向き、緑が北向きの風"""
    scaled = [np.nan_to_num(v) / MAX_WIND / 2 + 0.5 for v in (east, north)]
    save(path, np.stack([*scaled, np.zeros_like(scaled[0])], -1))


def save_rain(path, rate, wet, ground):
    """赤が降水の強さ(平方根)、緑が湿球温度(-40〜40℃)、青が地面の標高(0〜4000m)"""
    save(path, np.stack([np.sqrt(rate / MAX_RAIN), np.nan_to_num(wet, nan=20) / 80 + 0.5, ground / 4000], -1))


def load(time, bounds, step, folder=None):
    """1時刻の観測。folderを渡すと、CAPEもそこから読む"""
    grid = regrid(read(find(time), bounds), bounds, step)
    if folder:
        grid["CAPE"] = read_cape(time, bounds, step, folder)
    return grid


def fetch_cape(times, folder):
    """必要なCAPEのファイルをそろえる。読めなければNoneを返す"""
    try:
        for chunk in {chunk for time in times for chunk, *_ in cape_chunks(time)}:
            download(f"{ECMWF}/cape/chunk_{chunk}.om", Path(folder) / f"cape-{chunk}.om")
        return folder
    except OSError as error:
        print(f"注意: ECMWFのCAPEを読めませんでした({error})。前線などの厚い雲も積乱雲とみなすことがあります")


def credit_line(gpv, cape, radar=False):
    models = [name for name, used in (("JMA MSM", gpv), ("ECMWF", cape)) if used]
    # 気象庁のデータは、加工したことの表示が要る
    return "JMA Himawari / NOAA NESDIS" + (", 気象庁「ナウキャスト」を加工" if radar else "") + (f", {', '.join(models)} / Open-Meteo (CC BY 4.0)" if models else "")


def sequence_storms(job):
    """1時刻分の積乱雲。jobは(今と過去の観測, 格子間隔)"""
    grids, step = job
    top, core, anvil, _, stage = storms(grids[0], step, grids[1:])
    return top, core, anvil, stage


def sequence_motion(job):
    return motion_field(*job)


def sequence(args, folder):
    """複数の時刻を、雲の動きとともに書き出す"""
    if args.every % 10 or args.layers_every % args.every:
        raise SystemExit("--everyは10の倍数、--layers-everyは--everyの倍数にしてください")
    minutes = lambda n: timedelta(minutes=n)
    count = int((args.until - args.time) / minutes(args.every)) + 1
    times = [args.time + minutes(args.every * i) for i in range(count)]
    lags = (0,) if args.no_stage else (0, 20, 40)
    needed = sorted({t - minutes(lag) for t in times for lag in lags})
    km, stride = args.step * 111, args.layers_every // args.every
    cape = None if args.no_cape else fetch_cape(needed, folder)
    with ProcessPoolExecutor(4) as pool:
        print(f"観測を{len(needed)}時刻分読みます", flush=True)
        grids = dict(zip(needed, pool.map(load, needed, [args.bounds] * len(needed), [args.step] * len(needed), [cape] * len(needed))))
        jobs = [([grids[t - minutes(lag)] for lag in lags], args.step) for t in times]
        frames = list(pool.map(sequence_storms, jobs))
        pairs = lambda n: [(grids[a], grids[b], km, args.every * n, 1.0, args.step) for a, b in zip(times[::n], times[n::n])]
        motions = list(pool.map(sequence_motion, pairs(1)))
        layer_motions = list(pool.map(sequence_motion, pairs(stride)))
    gap = args.every * 60
    around = lambda i: ([(frames[i - 1], motions[i - 1], gap)] if i else []) + ([(frames[i + 1], motions[i], -gap)] if i + 1 < len(frames) else [])
    frames = [settle(frame, around(i), km) for i, frame in enumerate(frames)]

    def entries(kind, moments, moved):
        out = []
        for i, t in enumerate(moments):
            entry = {"time": f"{t:%Y-%m-%dT%H:%M:00Z}", "image": f"{args.output.name}-{t:%H%M}-{kind}.png"}
            if i < len(moved):
                east, south = moved[i]
                entry["motion"] = {
                    "width": east.shape[1], "height": east.shape[0],
                    "east": east.round(1).ravel().tolist(), "north": (-south).round(1).ravel().tolist(),
                }
            out.append(entry)
        return out

    gpv_used = False
    for i, t in enumerate(times):
        top, core, anvil, stage = frames[i]
        save_storms(args.output.parent / f"{args.output.name}-{t:%H%M}-storms.png", top, core, anvil, stage)
        if i % stride:
            continue
        gpv = None
        if not args.no_gpv:
            try:
                gpv, gpv_used = read_msm(t, args.bounds, args.step, folder), True
            except urllib.error.URLError as error:
                print(f"注意: {t:%H:%M}のMSMの雲量を読めませんでした({error})")
        save_layers(args.output.parent / f"{args.output.name}-{t:%H%M}-layers.png", *layers(grids[t], anvil, args.step, gpv))
    west, south, east, north = args.bounds
    meta = {
        "west": west, "south": south, "east": east, "north": north, "maxHeight": MAX_HEIGHT,
        "credit": credit_line(gpv_used, cape),
        "storms": entries("storms", times, motions), "layers": entries("layers", times[::stride], layer_motions),
    }
    Path(f"{args.output}.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    speeds = np.hypot(*np.stack(motions, 1))
    print(f"積乱雲 {len(times)}時刻、ほかの雲 {len(times[::stride])}時刻。雲の速さの中央値 {np.median(speeds):.0f}m/s、最大 {speeds.max():.0f}m/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("time", type=datetime.fromisoformat)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bounds", type=float, nargs=4, default=[124, 26, 150, 46], metavar=("西", "南", "東", "北"))
    parser.add_argument("--step", type=float, default=0.02, help="積乱雲の格子間隔(度)。ほかの雲はこの2倍")
    parser.add_argument("--no-gpv", action="store_true", help="隠れた下層雲を、GPVを使わず周囲の観測だけで補う")
    parser.add_argument("--no-cape", action="store_true", help="大気の不安定さを見ずに、雲の高さと厚さだけで積乱雲を決める")
    parser.add_argument("--no-stage", action="store_true", help="積乱雲の発達段階を調べず、すべて成熟期とする")
    parser.add_argument("--until", type=datetime.fromisoformat, help="この時刻までの並びを作る")
    parser.add_argument("--every", type=int, default=10, help="積乱雲の時間間隔(分)")
    parser.add_argument("--layers-every", type=int, default=30, help="ほかの雲の時間間隔(分)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if args.until:
            sequence(args, folder)
        else:
            single(args, folder)


def single(args, folder):
    """1時刻だけを書き出す"""
    # 発達段階は、20分前と40分前との違いから決める
    times = [args.time - timedelta(minutes=m) for m in ((0,) if args.no_stage else (0, 20, 40))]
    past = []
    cape = None if args.no_cape else fetch_cape(times, folder)
    with ProcessPoolExecutor(len(times)) as pool:
        jobs = [pool.submit(load, time, args.bounds, args.step, cape) for time in times]
        grid = jobs[0].result()
        try:
            past = [job.result() for job in jobs[1:]]
        except (SystemExit, OSError) as error:
            print(f"注意: 前の時刻の観測を読めませんでした({error})。積乱雲はすべて成熟期とします")
    top, core, anvil, mask, stage = storms(grid, args.step, past)
    gpv = None
    if not args.no_gpv:
        try:
            gpv = read_msm(args.time, args.bounds, args.step, folder)
        except urllib.error.URLError as error:
            print(f"注意: MSMの雲量を読めませんでした({error})。隠れた下層雲は周囲の観測だけで補います")
    amounts, tops, spread = layers(grid, anvil, args.step, gpv)
    save_storms(f"{args.output}-storms.png", top, core, anvil, stage)
    save_layers(f"{args.output}-layers.png", amounts, tops, spread)
    west, south, east, north = args.bounds
    meta = {
        "time": f"{args.time:%Y-%m-%dT%H:%M:00Z}", "west": west, "south": south, "east": east, "north": north,
        "maxHeight": MAX_HEIGHT, "credit": credit_line(gpv is not None, cape),
    }
    Path(f"{args.output}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("雲量の平均: " + " ".join(f"{n}{a:.2f}" for n, a in zip(("下層", "中層", "上層"), amounts.mean((0, 1)))))
    print("雲頂の高さの中央値(km): " + " ".join(f"{n}{np.median(tops[..., i][amounts[..., i] > 0.3]) / 1000:.1f}" for i, n in enumerate(("下層", "中層", "上層"))))
    print("下層の雲頂のばらつき(m) 10/50/90%: " + "/".join(f"{v:.0f}" for v in np.percentile(spread[amounts[..., 0] > 0.3], (10, 50, 90))))
    label, count = ndimage.label(mask, np.ones((3, 3)))
    each = ndimage.median(stage, label, range(1, count + 1)) if count else np.zeros(0)
    print(f"積乱雲 {count}か所(発達期 {(each < 0.35).sum()} 成熟期 {((each >= 0.35) & (each <= 0.65)).sum()} 衰弱期 {(each > 0.65).sum()})")
    order = np.argsort(ndimage.sum(mask, label, range(1, count + 1)))[::-1][:12]
    for i in order:
        y, x = ndimage.center_of_mass(label == i + 1)
        print(f"  東経{west + x * args.step:.2f} 北緯{north - y * args.step:.2f}  面積{(label == i + 1).sum() * (args.step * 111) ** 2 * 0.81:.0f}km2  雲頂{grid['CldTopHght'][label == i + 1].max() / 1000:.1f}km  段階{each[i]:.2f}")


if __name__ == "__main__":
    main()
