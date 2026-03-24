
import requests
import os
from urllib.parse import urljoin, urlencode
from commonPyLib.helpers import DateHelper

fmpBaseUrl = "https://financialmodelingprep.com/api"
fmpApiKey = os.getenv("FMP_API_KEY", "").strip()


def baseRequest(url, params: dict = {}):
    if not fmpApiKey:
        raise ValueError(
            "Missing FMP API key. Set environment variable FMP_API_KEY before running scripts."
        )
    params = {**params, "apikey": fmpApiKey}
    fullUrl = urljoin(f"{fmpBaseUrl}{url}", "?" + urlencode(params))
    res = requests.get(fullUrl)
    return res.json()

def convertPublishedDateToUnix(inputDate: str = None, informat: str = "%Y-%m-%d %H:%M:%S") -> int:
    if inputDate == None: return None
    return DateHelper.convertToUnix(inputDate, informat) 