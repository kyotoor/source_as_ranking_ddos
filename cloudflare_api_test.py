import marimo

__generated_with = "0.19.11"
app = marimo.App(width="medium")


@app.cell
def _():
    from cloudflare import Cloudflare
    import os

    return (Cloudflare,)


@app.cell
def _(Cloudflare):
    #api_email = "araki.ryosuke.ao3@is.naist.jp"
    #api_key = "489a2bf72a2e2431bc509ad5b1448140d31c5"
    asn = "13335"

    #api_email = "kyotoor@gmail.com"
    #api_key = "Nqifj6bZYzewBkEuzwIjYAyj2sDuv40_1czLPmtD"

    #client = Cloudflare(api_email = api_email, api_key = api_key)
    client = Cloudflare(api_token = "Nqifj6bZYzewBkEuzwIjYAyj2sDuv40_1czLPmtD")

    token = "Nqifj6bZYzewBkEuzwIjYAyj2sDuv40_1czLPmtD"

    response_layer3 = client.radar.attacks.layer3.timeseries(
        agg_interval = "1d",
        asn = 13335, # AS Number
        #ontinent = "",
        #date_end = self.date_end,
        date_range = "7d",
        #date_start = self.date_start,
        #direction = "origin",
        #ip_version = "",
        #location = "",
        #name = "",
        #protocol = "",
        #normalization= "",
    )


    response_layer7 = client.radar.attacks.layer7.timeseries(
        agg_interval = "1d",
        asn = asn, # AS Number
        continent = "",
        #date_end = date_end,
        date_range = "7d",
        #date_start = date_start,
        format = "",
        http_method = "",
        http_version = "",
        ip_version = "",
        location = "",
        mitigation_product = "DDOS",
        name = "", 
        normalization= ""
    )
    return (response_layer3,)


@app.cell
def _():
    import requests

    API_TOKEN = "Nqifj6bZYzewBkEuzwIjYAyj2sDuv40_1czLPmtD"

    url = "https://api.cloudflare.com/client/v4/radar/attacks/layer3/timeseries"

    params = {
        #"dateStart": "2026-02-01T00:00:00Z",
        #"dateEnd":   "2026-02-02T00:00:00Z",
        "dateRange": "7d",
        "aggInterval": "1d",
        "asn": "13335",
        "direction": "origin",
        "metric":"BYTES"
    }

    headers = {
        "Authorization": f"Bearer {API_TOKEN}",
        "Content-Type": "application/json"
    }

    r = requests.get(url, headers=headers, params=params)

    print(r.status_code)
    print(r.text)
    return


@app.cell
def _():
    return


@app.cell
def _(response_layer3):
    print(type(response_layer3.serie_0))
    return


@app.cell
def _(response_layer3):
    response_layer3.serie_0
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
