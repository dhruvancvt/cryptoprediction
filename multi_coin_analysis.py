#!/usr/bin/env python3
"""
Multi-Cryptocurrency Analysis and Comparison

This script performs ARIMA forecasting on multiple cryptocurrencies simultaneously
and provides comparative analysis and visualizations.
"""

import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
import time

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Import from local modules
try:
    from get_data import fetch_crypto_data, POPULAR_COINS
    from alerts import AlertManager, ConsoleNotifier, FileNotifier
except ImportError:
    logger = logging.getLogger(__name__)
    logger.warning("Could not import local modules. Some features may not work.")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiCoinAnalyzer:
    """Analyze multiple cryptocurrencies."""

    def __init__(self, data_dir='data', output_dir='output'):
        """
        Initialize multi-coin analyzer.

        Args:
            data_dir (str): Directory containing CSV data files
            output_dir (str): Directory for output files
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.coins_data = {}
        self.forecasts = {}
        self.models = {}

    def load_coin_data(self, coin_id):
        """
        Load data for a specific coin.

        Args:
            coin_id (str): Coin identifier

        Returns:
            pd.DataFrame: Price data
        """
        try:
            data_file = self.data_dir / f"{coin_id}_historical_data.csv"
            if not data_file.exists():
                logger.error(f"Data file not found: {data_file}")
                return None

            df = pd.read_csv(data_file)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)

            logger.info(f"Loaded {len(df)} records for {coin_id}")
            return df

        except Exception as e:
            logger.error(f"Error loading {coin_id} data: {str(e)}")
            return None

    def fit_model(self, coin_id, df, order=(1, 1, 1)):
        """
        Fit ARIMA model for a coin.

        Args:
            coin_id (str): Coin identifier
            df (pd.DataFrame): Price data
            order (tuple): ARIMA order

        Returns:
            Fitted model result
        """
        try:
            logger.info(f"Fitting ARIMA{order} model for {coin_id}...")
            model = SARIMAX(
                df['price'],
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            result = model.fit(disp=False)
            logger.info(f"{coin_id} - AIC: {result.aic:.2f}, BIC: {result.bic:.2f}")
            return result

        except Exception as e:
            logger.error(f"Error fitting model for {coin_id}: {str(e)}")
            return None

    def forecast_coin(self, coin_id, model_result, steps=7):
        """
        Generate forecast for a coin.

        Args:
            coin_id (str): Coin identifier
            model_result: Fitted model result
            steps (int): Forecast steps

        Returns:
            pd.Series: Forecasted values
        """
        try:
            forecast = model_result.get_forecast(steps=steps)
            forecast_values = forecast.predicted_mean

            last_date = model_result.data.dates[-1]
            forecast_index = pd.date_range(
                start=last_date,
                periods=steps + 1,
                freq='D'
            )[1:]

            forecast_series = pd.Series(forecast_values.values, index=forecast_index)
            return forecast_series

        except Exception as e:
            logger.error(f"Error forecasting {coin_id}: {str(e)}")
            return None

    def analyze_coins(self, coin_ids, forecast_days=7, order=(1, 1, 1)):
        """
        Analyze multiple coins.

        Args:
            coin_ids (list): List of coin identifiers
            forecast_days (int): Number of days to forecast
            order (tuple): ARIMA order

        Returns:
            dict: Analysis results
        """
        results = {}

        for i, coin_id in enumerate(coin_ids):
            logger.info(f"\n[{i+1}/{len(coin_ids)}] Analyzing {coin_id}...")

            # Load data
            df = self.load_coin_data(coin_id)
            if df is None:
                continue

            self.coins_data[coin_id] = df

            # Fit model
            model_result = self.fit_model(coin_id, df, order)
            if model_result is None:
                continue

            self.models[coin_id] = model_result

            # Generate forecast
            forecast = self.forecast_coin(coin_id, model_result, forecast_days)
            if forecast is None:
                continue

            self.forecasts[coin_id] = forecast

            # Calculate metrics
            current_price = df['price'].iloc[-1]
            forecast_final = forecast.iloc[-1]
            percent_change = ((forecast_final - current_price) / current_price) * 100

            results[coin_id] = {
                'current_price': current_price,
                'forecast_price': forecast_final,
                'percent_change': percent_change,
                'volatility': df['price'].std(),
                'aic': model_result.aic,
                'bic': model_result.bic
            }

            logger.info(f"{coin_id}: ${current_price:,.2f} → ${forecast_final:,.2f} ({percent_change:+.2f}%)")

        return results

    def plot_comparison(self, normalize=True):
        """
        Plot price comparison across coins.

        Args:
            normalize (bool): Normalize prices to start at 100
        """
        try:
            plt.figure(figsize=(14, 8))

            for coin_id, df in self.coins_data.items():
                coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())

                if normalize:
                    # Normalize to 100 at start
                    normalized = (df['price'] / df['price'].iloc[0]) * 100
                    plt.plot(df.index, normalized, label=coin_name, marker='o', markersize=3)
                else:
                    plt.plot(df.index, df['price'], label=coin_name, marker='o', markersize=3)

            plt.xlabel('Date')
            plt.ylabel('Normalized Price (Start = 100)' if normalize else 'Price (USD)')
            plt.title('Cryptocurrency Price Comparison')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()

            output_file = self.output_dir / 'price_comparison.png'
            plt.savefig(output_file)
            logger.info(f"Price comparison saved to {output_file}")
            plt.close()

        except Exception as e:
            logger.error(f"Error plotting comparison: {str(e)}")

    def plot_forecast_comparison(self):
        """Plot forecast comparison across coins."""
        try:
            fig, axes = plt.subplots(
                len(self.forecasts),
                1,
                figsize=(14, 4 * len(self.forecasts))
            )

            if len(self.forecasts) == 1:
                axes = [axes]

            for i, (coin_id, forecast) in enumerate(self.forecasts.items()):
                ax = axes[i]
                coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())

                df = self.coins_data[coin_id]

                # Plot historical
                ax.plot(
                    df.index,
                    df['price'],
                    label='Historical',
                    marker='o',
                    markersize=3
                )

                # Plot forecast
                ax.plot(
                    forecast.index,
                    forecast.values,
                    label='Forecast',
                    linestyle='--',
                    marker='s',
                    markersize=4,
                    color='red'
                )

                ax.set_xlabel('Date')
                ax.set_ylabel('Price (USD)')
                ax.set_title(f'{coin_name} Price Forecast')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.tick_params(axis='x', rotation=45)

            plt.tight_layout()
            output_file = self.output_dir / 'forecast_comparison.png'
            plt.savefig(output_file)
            logger.info(f"Forecast comparison saved to {output_file}")
            plt.close()

        except Exception as e:
            logger.error(f"Error plotting forecast comparison: {str(e)}")

    def generate_report(self, results, output_file='analysis_report.txt'):
        """
        Generate text report of analysis.

        Args:
            results (dict): Analysis results
            output_file (str): Output file name
        """
        try:
            report_path = self.output_dir / output_file

            with open(report_path, 'w') as f:
                f.write("=" * 80 + "\n")
                f.write("MULTI-CRYPTOCURRENCY ANALYSIS REPORT\n")
                f.write("=" * 80 + "\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Cryptocurrencies Analyzed: {len(results)}\n")
                f.write("=" * 80 + "\n\n")

                # Summary table
                f.write("SUMMARY\n")
                f.write("-" * 80 + "\n")
                f.write(f"{'Coin':<20} {'Current Price':>15} {'Forecast Price':>15} {'Change %':>12}\n")
                f.write("-" * 80 + "\n")

                for coin_id, data in sorted(results.items()):
                    coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())
                    f.write(
                        f"{coin_name:<20} "
                        f"${data['current_price']:>14,.2f} "
                        f"${data['forecast_price']:>14,.2f} "
                        f"{data['percent_change']:>11.2f}%\n"
                    )

                f.write("\n" + "=" * 80 + "\n\n")

                # Detailed analysis
                f.write("DETAILED ANALYSIS\n")
                f.write("=" * 80 + "\n\n")

                for coin_id, data in results.items():
                    coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())
                    f.write(f"{coin_name} ({coin_id})\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"  Current Price:    ${data['current_price']:,.2f}\n")
                    f.write(f"  Forecast Price:   ${data['forecast_price']:,.2f}\n")
                    f.write(f"  Predicted Change: {data['percent_change']:+.2f}%\n")
                    f.write(f"  Volatility (σ):   ${data['volatility']:,.2f}\n")
                    f.write(f"  Model AIC:        {data['aic']:.2f}\n")
                    f.write(f"  Model BIC:        {data['bic']:.2f}\n")
                    f.write("\n")

                # Rankings
                f.write("=" * 80 + "\n")
                f.write("RANKINGS\n")
                f.write("=" * 80 + "\n\n")

                # Sort by predicted gain
                sorted_by_gain = sorted(
                    results.items(),
                    key=lambda x: x[1]['percent_change'],
                    reverse=True
                )

                f.write("Highest Predicted Gains:\n")
                f.write("-" * 40 + "\n")
                for i, (coin_id, data) in enumerate(sorted_by_gain[:5], 1):
                    coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())
                    f.write(f"  {i}. {coin_name}: {data['percent_change']:+.2f}%\n")

                f.write("\n")

            logger.info(f"Report saved to {report_path}")
            print(f"\nDetailed report saved to: {report_path}")

        except Exception as e:
            logger.error(f"Error generating report: {str(e)}")

    def export_forecasts(self, output_file='forecasts.csv'):
        """
        Export all forecasts to CSV.

        Args:
            output_file (str): Output file name
        """
        try:
            all_forecasts = []

            for coin_id, forecast in self.forecasts.items():
                coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())
                for date, price in forecast.items():
                    all_forecasts.append({
                        'coin_id': coin_id,
                        'coin_name': coin_name,
                        'date': date,
                        'forecasted_price': price
                    })

            df = pd.DataFrame(all_forecasts)
            output_path = self.output_dir / output_file
            df.to_csv(output_path, index=False)
            logger.info(f"Forecasts exported to {output_path}")

        except Exception as e:
            logger.error(f"Error exporting forecasts: {str(e)}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Multi-Cryptocurrency Analysis and Forecasting'
    )
    parser.add_argument(
        '--coins',
        nargs='+',
        required=True,
        help='List of coin IDs to analyze (space-separated). Example: bitcoin ethereum solana'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory containing coin data CSV files (default: data/)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='output',
        help='Directory for output files (default: output/)'
    )
    parser.add_argument(
        '--forecast-days',
        type=int,
        default=7,
        help='Number of days to forecast (default: 7)'
    )
    parser.add_argument(
        '--order',
        type=int,
        nargs=3,
        default=[1, 1, 1],
        help='ARIMA order as three integers: p d q (default: 1 1 1)'
    )
    parser.add_argument(
        '--enable-alerts',
        action='store_true',
        help='Enable price alerts for significant forecast changes'
    )
    parser.add_argument(
        '--alert-threshold',
        type=float,
        default=10,
        help='Alert threshold percentage (default: 10)'
    )

    args = parser.parse_args()

    try:
        logger.info("=" * 80)
        logger.info("MULTI-CRYPTOCURRENCY ANALYSIS")
        logger.info("=" * 80)

        # Initialize analyzer
        analyzer = MultiCoinAnalyzer(args.data_dir, args.output_dir)

        # Analyze coins
        logger.info(f"\nAnalyzing {len(args.coins)} cryptocurrencies...")
        results = analyzer.analyze_coins(
            args.coins,
            forecast_days=args.forecast_days,
            order=tuple(args.order)
        )

        if not results:
            logger.error("No results generated. Check data files and try again.")
            sys.exit(1)

        # Generate visualizations
        logger.info("\nGenerating visualizations...")
        analyzer.plot_comparison(normalize=True)
        analyzer.plot_forecast_comparison()

        # Generate report
        logger.info("\nGenerating analysis report...")
        analyzer.generate_report(results)

        # Export forecasts
        analyzer.export_forecasts()

        # Check alerts if enabled
        if args.enable_alerts:
            logger.info("\nChecking alerts...")
            alert_manager = AlertManager([
                ConsoleNotifier(),
                FileNotifier('multi_coin_alerts.log')
            ])

            for coin_id, data in results.items():
                coin_name = POPULAR_COINS.get(coin_id, coin_id.capitalize())
                alert_manager.check_forecast_alert(
                    data['current_price'],
                    [data['forecast_price']],
                    coin_name,
                    args.alert_threshold
                )

        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("ANALYSIS COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Analyzed {len(results)} cryptocurrencies")
        logger.info(f"Forecast period: {args.forecast_days} days")
        logger.info(f"Output directory: {args.output_dir}")
        logger.info("=" * 80)

    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
