import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data(file_path):
    """
    Load Bitcoin historical data from CSV file.

    Args:
        file_path (str): Path to CSV file

    Returns:
        pd.DataFrame: Loaded and processed dataframe

    Raises:
        FileNotFoundError: If the CSV file doesn't exist
        ValueError: If required columns are missing
    """
    try:
        if not Path(file_path).exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)

        # Validate required columns
        required_columns = ['timestamp', 'price']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        # Convert timestamp to datetime and set as index
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)

        # Check for missing values
        if df['price'].isnull().any():
            logger.warning("Data contains missing values. Filling with forward fill.")
            df['price'].fillna(method='ffill', inplace=True)

        logger.info(f"Successfully loaded {len(df)} records")
        return df

    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def plot_price_trend(df, coin_name='Cryptocurrency', save_path=None):
    """
    Plot cryptocurrency price trend over time.

    Args:
        df (pd.DataFrame): DataFrame with price data
        coin_name (str): Name of the cryptocurrency
        save_path (str, optional): Path to save the plot
    """
    try:
        plt.figure(figsize=(12, 6))
        sns.lineplot(x=df.index, y=df['price'], marker='o', linestyle='-')
        plt.xlabel('Date')
        plt.ylabel(f'{coin_name} Price (USD)')
        plt.title(f'{coin_name} Price Over Time')
        plt.xticks(rotation=45)
        plt.grid()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            logger.info(f"Price trend plot saved to {save_path}")
        else:
            plt.show()

    except Exception as e:
        logger.error(f"Error plotting price trend: {str(e)}")


def check_stationarity(series, name="Series"):
    """
    Check if time series is stationary using ADF test.

    Args:
        series (pd.Series): Time series data
        name (str): Name of the series for logging

    Returns:
        bool: True if stationary, False otherwise
    """
    try:
        adf_test = adfuller(series.dropna())
        logger.info(f"\n{name} - ADF Test Results:")
        logger.info(f"  ADF Statistic: {adf_test[0]:.6f}")
        logger.info(f"  P-Value: {adf_test[1]:.6f}")
        logger.info(f"  Critical Values: {adf_test[4]}")

        is_stationary = adf_test[1] <= 0.05
        if is_stationary:
            logger.info(f"  Result: {name} is stationary (p-value <= 0.05)")
        else:
            logger.info(f"  Result: {name} is NOT stationary (p-value > 0.05)")

        return is_stationary

    except Exception as e:
        logger.error(f"Error in stationarity test: {str(e)}")
        return False


def prepare_data(df):
    """
    Prepare data by checking stationarity and applying differencing if needed.

    Args:
        df (pd.DataFrame): Input dataframe

    Returns:
        pd.DataFrame: Prepared dataframe
    """
    logger.info("Checking data stationarity...")

    is_stationary = check_stationarity(df['price'], "Original Series")

    if not is_stationary:
        logger.info("Applying differencing to make series stationary...")
        df['price_diff'] = df['price'].diff()
        check_stationarity(df['price_diff'], "Differenced Series")

    return df


def train_test_split(df, test_size=0.2):
    """
    Split data into training and testing sets.

    Args:
        df (pd.DataFrame): Input dataframe
        test_size (float): Proportion of data for testing

    Returns:
        tuple: (train_df, test_df)
    """
    split_index = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_index]
    test_df = df.iloc[split_index:]

    logger.info(f"Train set: {len(train_df)} records")
    logger.info(f"Test set: {len(test_df)} records")

    return train_df, test_df


def fit_arima_model(train_data, order=(1, 1, 1)):
    """
    Fit ARIMA/SARIMAX model to training data.

    Args:
        train_data (pd.Series): Training data
        order (tuple): ARIMA order (p, d, q)

    Returns:
        Fitted SARIMAX model result
    """
    try:
        logger.info(f"Fitting ARIMA model with order {order}...")
        model = SARIMAX(
            train_data,
            order=order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        result = model.fit(disp=False)
        logger.info("Model fitted successfully")
        logger.info(f"AIC: {result.aic:.2f}, BIC: {result.bic:.2f}")

        return result

    except Exception as e:
        logger.error(f"Error fitting ARIMA model: {str(e)}")
        raise


def evaluate_model(actual, predicted):
    """
    Calculate evaluation metrics for model performance.

    Args:
        actual (pd.Series): Actual values
        predicted (pd.Series): Predicted values

    Returns:
        dict: Dictionary of metrics
    """
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100

    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape
    }

    logger.info("\nModel Performance Metrics:")
    logger.info(f"  RMSE: ${rmse:,.2f}")
    logger.info(f"  MAE: ${mae:,.2f}")
    logger.info(f"  MAPE: {mape:.2f}%")

    return metrics


def plot_forecast(df, forecast_index, forecast_values, coin_name='Cryptocurrency', test_data=None, save_path=None):
    """
    Plot actual vs forecasted values.

    Args:
        df (pd.DataFrame): Historical data
        forecast_index (pd.DatetimeIndex): Forecast dates
        forecast_values (pd.Series): Forecasted values
        coin_name (str): Name of the cryptocurrency
        test_data (pd.Series, optional): Test data for validation
        save_path (str, optional): Path to save the plot
    """
    try:
        plt.figure(figsize=(14, 7))

        # Plot historical data
        sns.lineplot(
            x=df.index,
            y=df['price'],
            label='Historical Price',
            marker='o',
            linestyle='-'
        )

        # Plot test data if provided
        if test_data is not None:
            sns.lineplot(
                x=test_data.index,
                y=test_data,
                label='Actual Test Price',
                marker='s',
                linestyle='-',
                color='green'
            )

        # Plot forecast
        sns.lineplot(
            x=forecast_index,
            y=forecast_values,
            label='Forecasted Price',
            marker='o',
            linestyle='dashed',
            color='red'
        )

        plt.xlabel('Date')
        plt.ylabel(f'{coin_name} Price (USD)')
        plt.title(f'{coin_name} Price Forecast (ARIMA Model)')
        plt.xticks(rotation=45)
        plt.grid()
        plt.legend()
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            logger.info(f"Forecast plot saved to {save_path}")
        else:
            plt.show()

    except Exception as e:
        logger.error(f"Error plotting forecast: {str(e)}")


def forecast_future(model_result, steps=7):
    """
    Generate future price forecasts.

    Args:
        model_result: Fitted SARIMAX model result
        steps (int): Number of steps to forecast

    Returns:
        tuple: (forecast_index, forecast_values)
    """
    try:
        logger.info(f"Generating {steps}-day forecast...")
        forecast = model_result.get_forecast(steps=steps)

        # Get last date from the model
        last_date = model_result.data.dates[-1]
        forecast_index = pd.date_range(
            start=last_date,
            periods=steps + 1,
            freq='D'
        )[1:]

        forecast_values = forecast.predicted_mean

        logger.info("\nForecast Results:")
        for date, value in zip(forecast_index, forecast_values):
            logger.info(f"  {date.strftime('%Y-%m-%d')}: ${value:,.2f}")

        return forecast_index, forecast_values

    except Exception as e:
        logger.error(f"Error generating forecast: {str(e)}")
        raise


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Bitcoin Price Prediction using ARIMA Model'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='bitcoin_historical_data.csv',
        help='Path to CSV file with cryptocurrency historical data'
    )
    parser.add_argument(
        '--coin-name',
        type=str,
        default='Cryptocurrency',
        help='Name of the cryptocurrency for plot titles (default: Cryptocurrency)'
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
        '--test-size',
        type=float,
        default=0.2,
        help='Proportion of data for testing (default: 0.2)'
    )
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Disable interactive plots'
    )
    parser.add_argument(
        '--save-plots',
        type=str,
        help='Directory to save plots instead of displaying them'
    )
    parser.add_argument(
        '--validate',
        action='store_true',
        help='Perform train/test validation'
    )

    args = parser.parse_args()

    try:
        # Load data
        df = load_data(args.data)

        # Plot historical trend
        save_path = None
        if args.save_plots:
            Path(args.save_plots).mkdir(parents=True, exist_ok=True)
            save_path = Path(args.save_plots) / 'price_trend.png'

        if not args.no_plot:
            plot_price_trend(df, args.coin_name, save_path)

        # Check stationarity
        df = prepare_data(df)

        # Model training and validation
        if args.validate:
            logger.info("\n=== Training with validation ===")
            train_df, test_df = train_test_split(df, args.test_size)

            # Fit model on training data
            model_result = fit_arima_model(
                train_df['price'],
                order=tuple(args.order)
            )

            # Predict on test set
            test_predictions = model_result.forecast(steps=len(test_df))

            # Evaluate
            metrics = evaluate_model(test_df['price'].values, test_predictions)

            # Plot with test data
            forecast_index = test_df.index
            forecast_values = test_predictions

            if not args.no_plot:
                save_path = None
                if args.save_plots:
                    save_path = Path(args.save_plots) / 'validation_forecast.png'
                plot_forecast(
                    train_df,
                    forecast_index,
                    forecast_values,
                    args.coin_name,
                    test_df['price'],
                    save_path
                )

        # Fit final model on all data and forecast future
        logger.info("\n=== Training final model on full dataset ===")
        final_model = fit_arima_model(df['price'], order=tuple(args.order))

        # Generate future forecast
        forecast_index, forecast_values = forecast_future(
            final_model,
            steps=args.forecast_days
        )

        # Plot final forecast
        if not args.no_plot:
            save_path = None
            if args.save_plots:
                save_path = Path(args.save_plots) / 'future_forecast.png'
            plot_forecast(df, forecast_index, forecast_values, args.coin_name, save_path=save_path)

        # Print model summary
        logger.info("\n=== Model Summary ===")
        print(final_model.summary())

        logger.info("\n=== Forecast complete! ===")

    except FileNotFoundError as e:
        logger.error(str(e))
        logger.info("\nPlease ensure you have a CSV file with 'timestamp' and 'price' columns.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
