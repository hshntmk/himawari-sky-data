# himawari-sky-data

気象衛星ひまわりの雲の観測を、直近3時間分の画像と`latest.json`に変えてCloudflareに置く処理です。Webアプリ「さっきまでの空」が読みます。

GitHub Actionsで20分ごとに動きます(`.github/workflows/update.yml`)。混んでいるときは遅れたり、1回飛んだりします。

## 設定

Settings → Secrets and variables → Actionsに登録します。

| 種類 | 名前 | 値 |
| --- | --- | --- |
| Secrets | `CLOUDFLARE_API_TOKEN` | Workersを編集できるAPIトークン |
| Variables | `CLOUDFLARE_ACCOUNT_ID` | CloudflareのアカウントID |

`CLOUDFLARE_ACCOUNT_ID`がない間、定期実行は何もしません。Actionsの画面から手動で動かすと、Cloudflareには置かず変換だけを試せます。止めたいときも、この値を消します。

リポジトリに60日間動きがないと、GitHubが定期実行を止めます。Actionsの画面でワークフローを有効に戻すと、また動きます。

## 手元で動かす

```bash
pip install -r requirements.txt
```

```bash
python app/worker/update.py
```

画像は`app/data`、途中の結果は`app/cache`に入ります。オプションは`--help`で出ます。

`app/worker`と`tools`のコードは別のリポジトリから書き出したものです。ここで直しても、次の書き出しで上書きされます。

## 使っているデータ

- [NOAA/NESDISのひまわり雲プロダクト](https://registry.opendata.aws/noaa-himawari/)(元の観測は気象庁のひまわり)
- 気象庁MSMとECMWFの予報。[Open-Meteo](https://github.com/open-meteo/open-data)が公開している変換済みのデータ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja))。ECMWFの予報は© European Centre for Medium-Range Weather Forecasts (ECMWF)
- 気象庁「高解像度降水ナウキャスト」(https://www.jma.go.jp/bosai/nowc/)。雨と雪の強さに、過去の観測だけを使います

画像はこれらを加工したもので、元の観測や予報そのものではありません。気象庁、NOAA、ECMWFが作成したものでも、認めたものでもありません。使うときは、上の提供元の条件に従って出典を書いてください。
