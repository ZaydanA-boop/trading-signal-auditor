"""Quick connection test — run this to verify Alpaca paper credentials work."""
import os, sys

key    = os.environ.get("ALPACA_API_KEY", "")
secret = os.environ.get("ALPACA_SECRET_KEY", "")

if not key or not secret:
    print("ERROR: ALPACA_API_KEY or ALPACA_SECRET_KEY not set.")
    print("  Set them with:")
    print('  $env:ALPACA_API_KEY    = "PKxxx..."')
    print('  $env:ALPACA_SECRET_KEY = "xxx..."')
    sys.exit(1)

import alpaca_trade_api as tradeapi
BASE = "https://paper-api.alpaca.markets"

try:
    api     = tradeapi.REST(key, secret, BASE, api_version="v2")
    account = api.get_account()
    print(f"Connected to Alpaca PAPER account.")
    print(f"  Account status : {account.status}")
    print(f"  Buying power   : ${float(account.buying_power):,.2f}")
    print(f"  Portfolio value: ${float(account.portfolio_value):,.2f}")
    print(f"  Cash           : ${float(account.cash):,.2f}")
    print()
    print("Ready for paper trading.")
except Exception as e:
    print(f"Connection failed: {e}")
    print("Double-check your API key and secret.")
