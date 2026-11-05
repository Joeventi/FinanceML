import json
import os
import threading
from typing import List
from . import FMP
from .models import HistoricalPriceItem


class CachedFMP:
    """FMP wrapper with file-based caching for historical price data"""

    def __init__(self, cache_dir: str = "app/cache/fmp"):
        self.cache_dir = cache_dir
        self.cache_file = os.path.join(cache_dir, "price_cache.json")
        self.cache = self._load_cache()
        self._lock = threading.Lock()
        self._dirty_count = 0

        # Ensure cache directory exists
        os.makedirs(cache_dir, exist_ok=True)
    
    def _load_cache(self) -> dict:
        """Load cache from file"""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r') as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}
    
    def _save_cache(self):
        """Save cache to file (thread-safe)"""
        try:
            with self._lock:
                self._save_cache_locked()
        except Exception:
            pass

    def _save_cache_locked(self):
        """Save cache to file (caller must hold self._lock)"""
        with open(self.cache_file, 'w') as f:
            json.dump(dict(self.cache), f, indent=2)

    def flush_cache(self):
        """Force-save cache to disk (call from main thread after batch operations)"""
        with self._lock:
            if self._dirty_count > 0:
                self._save_cache_locked()
                self._dirty_count = 0
    
    def _get_cache_key(self, ticker: str, start: str, end: str) -> str:
        """Generate cache key for ticker and date range"""
        return f"{ticker}_{start}_{end}"
    
    def _serialize_prices(self, prices: List[HistoricalPriceItem]) -> List[dict]:
        """Convert HistoricalPriceItem objects to serializable dicts"""
        return [
            {
                "date": p.date,
                "open": p.open,
                "high": p.high,
                "low": p.low,
                "close": p.close,
                "changePercent": p.changePercent1D,
                "volume": p.volume
            }
            for p in prices
        ]
    
    def _deserialize_prices(self, data: List[dict]) -> List[HistoricalPriceItem]:
        """Convert serialized dicts back to HistoricalPriceItem objects"""
        return [
            HistoricalPriceItem(
                date=item["date"],
                open=item["open"],
                high=item["high"],
                low=item["low"],
                close=item["close"],
                changePercent1D=item["changePercent"],
                volume=item["volume"]
            )
            for item in data
        ]
    
    def getTickerHistoricalPrices(self, ticker: str, start: str, end: str, refresh: bool = False) -> List[HistoricalPriceItem]:
        """Get historical prices with caching.

        Pass refresh=True to bypass the cache *read* and always fetch fresh data
        from the API (still writes the fresh result back, so a just-settled bar
        replaces any stale intraday snapshot cached earlier the same day).
        """
        cache_key = self._get_cache_key(ticker, start, end)
        
        # Check cache first (skipped when refresh=True so the post-close run
        # re-fetches the now-settled close instead of reusing the intraday bar
        # that the pre-close run cached a few minutes earlier)
        if not refresh and cache_key in self.cache:
            try:
                cached_data = self.cache[cache_key]
                return self._deserialize_prices(cached_data)
            except Exception as e:
                print(f"Warning: Could not deserialize cached data for {cache_key}: {e}")
                # Fall through to API call
        
        # Not in cache, fetch from API
        try:
            prices = FMP.getTickerHistoricalPrices(ticker, start, end)

            # Cache the result (thread-safe, batch saves for performance)
            with self._lock:
                self.cache[cache_key] = self._serialize_prices(prices)
                self._dirty_count += 1
                if self._dirty_count >= 100:
                    self._save_cache_locked()
                    self._dirty_count = 0

            return prices
        except Exception as e:
            print(f"Error fetching prices for {ticker} ({start} to {end}): {e}")
            return []
    
    def clear_cache(self):
        """Clear all cached data"""
        self.cache = {}
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)
    
    def get_cache_stats(self) -> dict:
        """Get cache statistics"""
        return {
            "total_entries": len(self.cache),
            "cache_file_size": os.path.getsize(self.cache_file) if os.path.exists(self.cache_file) else 0,
            "cache_file_path": self.cache_file
        }


# Create a global instance
cached_fmp = CachedFMP()
