from unittest.mock import patch
import pandas as pd
import fetch


fake = pd.DataFrame({
    "time": [1790481600, 1790481610],
    "icao24": ["a1b2c3", "a1b2c3"],
    "callsign": ["SWA123", "SWA123"],
    "lat": [33.36, 33.37], "lon": [-116.86, -116.86],
    "baroaltitude": [10668.0, 10668.0], "geoaltitude": [10700.0, 10700.0],
    "velocity": [230.0, 230.0], "heading": [0.0, 0.0],
    "vertrate": [0.0, 0.0], "onground": [False, False],
})

with patch("pyopensky.trino.Trino") as FakeTrino:
    FakeTrino.return_value.query.return_value = fake
    fetch.fetch_night("2026-09-29 22:00", "2026-09-30 01:00")


    first_sql = FakeTrino.return_value.query.call_args_list[0].args[0]
    print(first_sql)





