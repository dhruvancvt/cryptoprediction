#!/usr/bin/env python3
"""
Bitcoin Historical Data Fetcher

This script fetches Bitcoin historical price data from CoinGecko's public API
and saves it to a CSV file suitable for use with arima.py.

CoinGecko API is free and doesn't require authentication for basic usage.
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


def fetch_bitcoin_data(days=365, vs_currency='usd'):
    """
    Fetch Bitcoin historical price data from CoinGecko API.

    Args:
        days (int): Number of days of historical data to fetch
        vs_currency (str): Currency to compare against (default: usd)

    Returns:
        pd.DataFrame: DataFrame with timestamp and price columns

    Raises:
        requests.exceptions.RequestException: If API request fails
    """
    try:
        logger.info(f"Fetching {days} days of Bitcoin price data from CoinGecko...")

        # CoinGecko market chart endpoint
        url = f"{COINGECKO_API}/coins/bitcoin/market_chart"
        params = {
            'vs_currency': vs_currency,
            'days': days,
            'interval': 'daily'
        }

        response = requests.get(url, params=params, timeout=30)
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
        logger.info(f"Price range: ${df['price'].min():,.2f} to ${df['price'].max():,.2f}")

        return df

    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching data from API: {str(e)}")
        raise
    except Exception as e:
        logger.error(f"Error processing data: {str(e)}")
        raise


def generate_sample_data(days=90, start_price=40000):
    """
    Generate synthetic Bitcoin price data for testing purposes.

    This creates realistic-looking price movements using a random walk model.

    Args:
        days (int): Number of days of data to generate
        start_price (float): Starting Bitcoin price

    Returns:
        pd.DataFrame: DataFrame with timestamp and price columns
    """
    import numpy as np

    logger.info(f"Generating {days} days of sample Bitcoin price data...")

    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate dates
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days-1)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')

    # Generate price data using geometric Brownian motion
    # This simulates realistic price movements
    returns = np.random.normal(0.001, 0.02, days)  # Mean return 0.1%, std 2%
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
    logger.info(f"Price range: ${df['price'].min():,.2f} to ${df['price'].max():,.2f}")
    logger.warning("NOTE: This is synthetic data for testing only, not real Bitcoin prices!")

    return df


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
        description='Fetch Bitcoin historical price data for ARIMA forecasting'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='bitcoin_historical_data.csv',
        help='Output CSV file path (default: bitcoin_historical_data.csv)'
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
        default=40000,
        help='Starting price for sample data generation (default: 40000)'
    )

    args = parser.parse_args()

    try:
        if args.sample:
            # Generate sample data
            df = generate_sample_data(days=args.days, start_price=args.start_price)
        else:
            # Fetch real data from CoinGecko
            df = fetch_bitcoin_data(days=args.days, vs_currency=args.currency)
            # Respect API rate limits
            time.sleep(1)

        # Save to CSV
        save_to_csv(df, args.output)

        logger.info("\n=== Success! ===")
        logger.info(f"You can now run: python arima.py --data {args.output}")

    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
