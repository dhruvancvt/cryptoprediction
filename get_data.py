#!/usr/bin/env python3
"""
Cryptocurrency Historical Data Fetcher

This script fetches cryptocurrency historical price data from CoinGecko's public API
and saves it to a CSV file suitable for use with arima.py.

CoinGecko API is free and doesn't require authentication for basic usage.
Supports Bitcoin, Ethereum, and many other cryptocurrencies.
"""

import argparse
import logging
import sys
from datetime import datetime, timedelta
import time

import pandas as pd
import requests

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# CoinGecko API endpoint
COINGECKO_API = "https://api.coingecko.com/api/v3"

# Popular cryptocurrencies (CoinGecko IDs)
POPULAR_COINS = {
    'bitcoin': 'Bitcoin (BTC)',
    'ethereum': 'Ethereum (ETH)',
    'cardano': 'Cardano (ADA)',
    'solana': 'Solana (SOL)',
    'ripple': 'Ripple (XRP)',
    'polkadot': 'Polkadot (DOT)',
    'dogecoin': 'Dogecoin (DOGE)',
    'avalanche-2': 'Avalanche (AVAX)',
    'chainlink': 'Chainlink (LINK)',
    'polygon': 'Polygon (MATIC)',
    'litecoin': 'Litecoin (LTC)',
    'binancecoin': 'Binance Coin (BNB)',
    'uniswap': 'Uniswap (UNI)',
    'stellar': 'Stellar (XLM)',
    'monero': 'Monero (XMR)',
}

# Default start prices for sample data generation
DEFAULT_START_PRICES = {
    'bitcoin': 40000,
    'ethereum': 2500,
    'cardano': 0.50,
    'solana': 100,
    'ripple': 0.60,
    'polkadot': 7.50,
    'dogecoin': 0.08,
    'avalanche-2': 35,
    'chainlink': 15,
    'polygon': 0.80,
    'litecoin': 70,
    'binancecoin': 300,
    'uniswap': 6,
    'stellar': 0.12,
    'monero': 150,
}


def list_available_coins():
    """
    Display list of popular supported cryptocurrencies.
    """
    print("\n=== Popular Cryptocurrencies ===\n")
    print(f"{'CoinGecko ID':<20} {'Name':<30}")
    print("-" * 50)
    for coin_id, name in sorted(POPULAR_COINS.items()):
        print(f"{coin_id:<20} {name:<30}")
    print("\n" + "=" * 50)
    print("\nYou can use any coin ID from CoinGecko.")
    print("Visit https://www.coingecko.com/ to find more coin IDs.")
    print("\nExample usage:")
    print("  python get_data.py --coin ethereum --days 365")
    print("  python get_data.py --coin solana --output solana_data.csv\n")


def verify_coin_exists(coin_id):
    """
    Verify if a coin exists on CoinGecko.

    Args:
        coin_id (str): CoinGecko coin ID

    Returns:
        bool: True if coin exists, False otherwise
    """
    try:
        url = f"{COINGECKO_API}/coins/{coin_id}"
        response = requests.get(url, timeout=10)
        return response.status_code == 200
    except:
        return False


def fetch_crypto_data(coin_id='bitcoin', days=365, vs_currency='usd'):
    """
    Fetch cryptocurrency historical price data from CoinGecko API.

    Args:
        coin_id (str): CoinGecko coin ID (e.g., 'bitcoin', 'ethereum')
        days (int): Number of days of historical data to fetch
        vs_currency (str): Currency to compare against (default: usd)

    Returns:
        pd.DataFrame: DataFrame with timestamp and price columns

    Raises:
        requests.exceptions.RequestException: If API request fails
        ValueError: If coin doesn't exist
    """
    try:
        coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())
        logger.info(f"Fetching {days} days of {coin_name} price data from CoinGecko...")

        # CoinGecko market chart endpoint
        url = f"{COINGECKO_API}/coins/{coin_id}/market_chart"
        params = {
            'vs_currency': vs_currency,
            'days': days,
            'interval': 'daily'
        }

        response = requests.get(url, params=params, timeout=30)

        if response.status_code == 404:
            raise ValueError(f"Coin '{coin_id}' not found. Use --list-coins to see available coins.")

        response.raise_for_status()

        data = response.json()

        if 'prices' not in data:
            raise ValueError("Unexpected API response format")

        # Extract prices (format: [[timestamp_ms, price], ...])
        prices = data['prices']

        # Convert to DataFrame
        df = pd.DataFrame(prices, columns=['timestamp', 'price'])

        # Convert timestamp from milliseconds to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

        logger.info(f"Successfully fetched {len(df)} data points")
        logger.info(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        logger.info(f"Price range: ${df['price'].min():,.6f} to ${df['price'].max():,.6f}")

        return df

    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching data from API: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Error processing data: {str(e)}")
        raise


def generate_sample_data(coin_id='bitcoin', days=90, start_price=None):
    """
    Generate synthetic cryptocurrency price data for testing purposes.

    This creates realistic-looking price movements using a random walk model.

    Args:
        coin_id (str): Coin identifier for naming
        days (int): Number of days of data to generate
        start_price (float): Starting price (uses defaults if None)

    Returns:
        pd.DataFrame: DataFrame with timestamp and price columns
    """
    import numpy as np

    if start_price is None:
        start_price = DEFAULT_START_PRICES.get(coin_id, 100)

    coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())
    logger.info(f"Generating {days} days of sample {coin_name} price data...")

    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days-1)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')

    # Generate price data using geometric Brownian motion
    # This simulates realistic price movements
    # Higher volatility for smaller coins
    volatility = 0.02 if coin_id in ['bitcoin', 'ethereum'] else 0.04
    returns = np.random.normal(0.001, volatility, days)  # Mean return 0.1%
    price_multipliers = np.exp(returns)
    prices = [start_price]

    for multiplier in price_multipliers[1:]:
        prices.append(prices[-1] * multiplier)

    df = pd.DataFrame({
        'timestamp': dates,
        'price': prices
    })

    logger.info(f"Generated {len(df)} data points")
    logger.info(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    logger.info(f"Price range: ${df['price'].min():,.6f} to ${df['price'].max():,.6f}")
    logger.warning(f"NOTE: This is synthetic data for testing only, not real {coin_name} prices!")

    return df


def fetch_multiple_coins(coin_ids, days=365, vs_currency='usd', output_dir='data'):
    """
    Fetch data for multiple cryptocurrencies.

    Args:
        coin_ids (list): List of coin IDs to fetch
        days (int): Number of days of historical data
        vs_currency (str): Currency to compare against
        output_dir (str): Directory to save CSV files

    Returns:
        dict: Dictionary mapping coin_id to DataFrame
    """
    from pathlib import Path

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = {}

    for i, coin_id in enumerate(coin_ids):
        try:
            logger.info(f"\n[{i+1}/{len(coin_ids)}] Fetching {coin_id}...")
            df = fetch_crypto_data(coin_id, days, vs_currency)

            # Save to file
            output_file = output_path / f"{coin_id}_historical_data.csv"
            df.to_csv(output_file, index=False)
            logger.info(f"Saved to {output_file}")

            results[coin_id] = df

            # Respect API rate limits
            if i < len(coin_ids) - 1:
                time.sleep(2)

        except Exception as e:
            logger.error(f"Failed to fetch {coin_id}: {str(e)}")
            continue

    return results


def save_to_csv(df, output_file):
    """
    Save DataFrame to CSV file.

    Args:
        df (pd.DataFrame): DataFrame to save
        output_file (str): Output file path
    """
    try:
        df.to_csv(output_file, index=False)
        logger.info(f"Data saved to {output_file}")
        logger.info(f"File size: {len(df)} rows")

    except Exception as e:
        logger.error(f"Error saving to CSV: {str(e)}")
        raise


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Fetch cryptocurrency historical price data for ARIMA forecasting'
    )
    parser.add_argument(
        '--coin',
        type=str,
        default='bitcoin',
        help='Cryptocurrency ID from CoinGecko (default: bitcoin). Use --list-coins to see options.'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output CSV file path (default: {coin}_historical_data.csv)'
    )
    parser.add_argument(
        '--days',
        type=int,
        default=365,
        help='Number of days of historical data to fetch (default: 365)'
    )
    parser.add_argument(
        '--currency',
        type=str,
        default='usd',
        help='Currency to compare against (default: usd)'
    )
    parser.add_argument(
        '--sample',
        action='store_true',
        help='Generate synthetic sample data instead of fetching from API'
    )
    parser.add_argument(
        '--start-price',
        type=float,
        help='Starting price for sample data generation (uses defaults if not specified)'
    )
    parser.add_argument(
        '--list-coins',
        action='store_true',
        help='List popular cryptocurrencies and exit'
    )
    parser.add_argument(
        '--multiple',
        nargs='+',
        help='Fetch multiple coins at once (space-separated). Example: --multiple bitcoin ethereum solana'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data',
        help='Output directory for multiple coins (default: data/)'
    )

    args = parser.parse_args()

    try:
        # List coins and exit
        if args.list_coins:
            list_available_coins()
            return

        # Fetch multiple coins
        if args.multiple:
            logger.info(f"Fetching data for {len(args.multiple)} cryptocurrencies...")
            results = fetch_multiple_coins(
                args.multiple,
                days=args.days,
                vs_currency=args.currency,
                output_dir=args.output_dir
            )
            logger.info(f"\n=== Success! ===")
            logger.info(f"Fetched {len(results)} out of {len(args.multiple)} coins")
            logger.info(f"Data saved to {args.output_dir}/ directory")
            logger.info(f"\nExample usage:")
            for coin_id in results.keys():
                logger.info(f"  python arima.py --data {args.output_dir}/{coin_id}_historical_data.csv")
            return

        # Single coin mode
        coin_id = args.coin.lower()

        # Determine output filename
        if args.output:
            output_file = args.output
        else:
            output_file = f"{coin_id}_historical_data.csv"

        if args.sample:
            # Generate sample data
            df = generate_sample_data(
                coin_id=coin_id,
                days=args.days,
                start_price=args.start_price
            )
        else:
            # Fetch real data from CoinGecko
            df = fetch_crypto_data(
                coin_id=coin_id,
                days=args.days,
                vs_currency=args.currency
            )
            # Respect API rate limits
            time.sleep(1)

        # Save to CSV
        save_to_csv(df, output_file)

        logger.info("\n=== Success! ===")
        logger.info(f"You can now run: python arima.py --data {output_file}")

    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
