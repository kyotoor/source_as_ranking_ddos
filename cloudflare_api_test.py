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
    asn = "2516"

    #api_email = "kyotoor@gmail.com"
    #api_key = "Nqifj6bZYzewBkEuzwIjYAyj2sDuv40_1czLPmtD"

    #client = Cloudflare(api_email = api_email, api_key = api_key)
    client = Cloudflare(api_token = "Nqifj6bZYzewBkEuzwIjYAyj2sDuv40_1czLPmtD")


    response = client.radar.attacks.layer3.timeseries(
        agg_interval = "1d",
        asn = asn, # AS Number
        continent = "",
        #date_end = self.date_end,
        date_range = "7d",
        #date_start = self.date_start,
        direction = "ORIGIN",
        ip_version = "",
        location = "",
        name = "",
        protocol = "",
        normalization= "",
    )
    return (response,)


@app.cell
def _():
    return


@app.cell
def _(response):
    print(type(response.serie_0))
    return


@app.cell
def _(response):
    response.serie_0.values
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
