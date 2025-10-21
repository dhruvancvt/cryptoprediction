#!/usr/bin/env python3
"""
Cryptocurrency Price Alert System

This module provides a comprehensive alert system for cryptocurrency price monitoring
and forecast-based alerts. Supports multiple notification methods including console,
email, and file logging.
"""

import argparse
import logging
import sys
import json
from datetime import datetime
from pathlib import Path
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AlertType:
    """Alert type constants."""
    PRICE_ABOVE = 'price_above'
    PRICE_BELOW = 'price_below'
    PRICE_CHANGE_PERCENT = 'price_change_percent'
    FORECAST_INCREASE = 'forecast_increase'
    FORECAST_DECREASE = 'forecast_decrease'
    FORECAST_VOLATILITY = 'forecast_volatility'


class AlertNotifier:
    """Base class for alert notifications."""

    def send(self, alert_message):
        """Send alert notification."""
        raise NotImplementedError


class ConsoleNotifier(AlertNotifier):
    """Console-based alert notifications."""

    def send(self, alert_message):
        """Print alert to console."""
        print("\n" + "=" * 70)
        print(f"🚨 ALERT: {alert_message['title']}")
        print("=" * 70)
        print(f"Type: {alert_message['type']}")
        print(f"Cryptocurrency: {alert_message.get('coin', 'Unknown')}")
        print(f"Message: {alert_message['message']}")
        print(f"Current Value: {alert_message.get('current_value', 'N/A')}")
        print(f"Threshold: {alert_message.get('threshold', 'N/A')}")
        print(f"Timestamp: {alert_message['timestamp']}")
        print("=" * 70 + "\n")
        logger.info(f"Console alert sent: {alert_message['title']}")


class FileNotifier(AlertNotifier):
    """File-based alert notifications."""

    def __init__(self, log_file='alerts.log'):
        """
        Initialize file notifier.

        Args:
            log_file (str): Path to alert log file
        """
        self.log_file = log_file

    def send(self, alert_message):
        """Append alert to log file."""
        try:
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(alert_message) + '\n')
            logger.info(f"Alert logged to {self.log_file}")
        except Exception as e:
            logger.error(f"Error writing to alert log: {str(e)}")


class EmailNotifier(AlertNotifier):
    """Email-based alert notifications."""

    def __init__(self, smtp_server, smtp_port, sender_email, sender_password, recipient_email):
        """
        Initialize email notifier.

        Args:
            smtp_server (str): SMTP server address
            smtp_port (int): SMTP port
            sender_email (str): Sender email address
            sender_password (str): Sender email password
            recipient_email (str): Recipient email address
        """
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.sender_email = sender_email
        self.sender_password = sender_password
        self.recipient_email = recipient_email

    def send(self, alert_message):
        """Send alert via email."""
        try:
            msg = MIMEMultipart()
            msg['From'] = self.sender_email
            msg['To'] = self.recipient_email
            msg['Subject'] = f"Crypto Alert: {alert_message['title']}"

            body = f"""
Cryptocurrency Price Alert

Type: {alert_message['type']}
Cryptocurrency: {alert_message.get('coin', 'Unknown')}
Message: {alert_message['message']}
Current Value: {alert_message.get('current_value', 'N/A')}
Threshold: {alert_message.get('threshold', 'N/A')}
Timestamp: {alert_message['timestamp']}

This is an automated alert from the Cryptocurrency Prediction System.
"""
            msg.attach(MIMEText(body, 'plain'))

            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.send_message(msg)

            logger.info(f"Email alert sent to {self.recipient_email}")

        except Exception as e:
            logger.error(f"Error sending email alert: {str(e)}")


class AlertManager:
    """Manages cryptocurrency price alerts."""

    def __init__(self, notifiers=None):
        """
        Initialize alert manager.

        Args:
            notifiers (list): List of AlertNotifier instances
        """
        self.notifiers = notifiers or [ConsoleNotifier()]
        self.triggered_alerts = []

    def add_notifier(self, notifier):
        """Add a notification method."""
        self.notifiers.append(notifier)

    def trigger_alert(self, alert_type, title, message, coin='Unknown', current_value=None, threshold=None):
        """
        Trigger an alert.

        Args:
            alert_type (str): Type of alert
            title (str): Alert title
            message (str): Alert message
            coin (str): Cryptocurrency name
            current_value: Current value that triggered the alert
            threshold: Threshold value for the alert
        """
        alert_message = {
            'type': alert_type,
            'title': title,
            'message': message,
            'coin': coin,
            'current_value': current_value,
            'threshold': threshold,
            'timestamp': datetime.now().isoformat()
        }

        for notifier in self.notifiers:
            notifier.send(alert_message)

        self.triggered_alerts.append(alert_message)

    def check_price_threshold(self, current_price, threshold, alert_type, coin='Cryptocurrency'):
        """
        Check if price crosses a threshold.

        Args:
            current_price (float): Current price
            threshold (float): Threshold price
            alert_type (str): Type of threshold alert
            coin (str): Cryptocurrency name
        """
        if alert_type == AlertType.PRICE_ABOVE and current_price > threshold:
            self.trigger_alert(
                alert_type=alert_type,
                title=f"{coin} Price Above Threshold",
                message=f"{coin} price (${current_price:,.2f}) is above the threshold of ${threshold:,.2f}",
                coin=coin,
                current_value=f"${current_price:,.2f}",
                threshold=f"${threshold:,.2f}"
            )
            return True

        elif alert_type == AlertType.PRICE_BELOW and current_price < threshold:
            self.trigger_alert(
                alert_type=alert_type,
                title=f"{coin} Price Below Threshold",
                message=f"{coin} price (${current_price:,.2f}) is below the threshold of ${threshold:,.2f}",
                coin=coin,
                current_value=f"${current_price:,.2f}",
                threshold=f"${threshold:,.2f}"
            )
            return True

        return False

    def check_price_change(self, old_price, new_price, threshold_percent, coin='Cryptocurrency'):
        """
        Check if price change exceeds percentage threshold.

        Args:
            old_price (float): Previous price
            new_price (float): Current price
            threshold_percent (float): Percentage threshold
            coin (str): Cryptocurrency name
        """
        percent_change = ((new_price - old_price) / old_price) * 100

        if abs(percent_change) >= threshold_percent:
            direction = "increased" if percent_change > 0 else "decreased"
            self.trigger_alert(
                alert_type=AlertType.PRICE_CHANGE_PERCENT,
                title=f"{coin} Price Change Alert",
                message=f"{coin} price {direction} by {abs(percent_change):.2f}% (${old_price:,.2f} → ${new_price:,.2f})",
                coin=coin,
                current_value=f"{percent_change:+.2f}%",
                threshold=f"{threshold_percent}%"
            )
            return True

        return False

    def check_forecast_alert(self, current_price, forecast_prices, coin='Cryptocurrency', threshold_percent=10):
        """
        Check forecast for significant price movements.

        Args:
            current_price (float): Current price
            forecast_prices (list): List of forecasted prices
            coin (str): Cryptocurrency name
            threshold_percent (float): Percentage threshold for alerts
        """
        if not forecast_prices:
            return

        final_forecast = forecast_prices[-1]
        percent_change = ((final_forecast - current_price) / current_price) * 100

        # Alert on significant increase
        if percent_change >= threshold_percent:
            self.trigger_alert(
                alert_type=AlertType.FORECAST_INCREASE,
                title=f"{coin} Forecast: Significant Increase",
                message=f"Forecast predicts {coin} will increase by {percent_change:.2f}% (${current_price:,.2f} → ${final_forecast:,.2f})",
                coin=coin,
                current_value=f"${final_forecast:,.2f}",
                threshold=f"+{threshold_percent}%"
            )
            return True

        # Alert on significant decrease
        elif percent_change <= -threshold_percent:
            self.trigger_alert(
                alert_type=AlertType.FORECAST_DECREASE,
                title=f"{coin} Forecast: Significant Decrease",
                message=f"Forecast predicts {coin} will decrease by {abs(percent_change):.2f}% (${current_price:,.2f} → ${final_forecast:,.2f})",
                coin=coin,
                current_value=f"${final_forecast:,.2f}",
                threshold=f"-{threshold_percent}%"
            )
            return True

        # Check volatility in forecast
        forecast_std = pd.Series(forecast_prices).std()
        volatility_percent = (forecast_std / current_price) * 100

        if volatility_percent >= 5:  # High volatility threshold
            self.trigger_alert(
                alert_type=AlertType.FORECAST_VOLATILITY,
                title=f"{coin} Forecast: High Volatility",
                message=f"Forecast shows high volatility ({volatility_percent:.2f}%) for {coin}",
                coin=coin,
                current_value=f"{volatility_percent:.2f}%",
                threshold="5%"
            )
            return True

        return False


def load_alert_config(config_file):
    """
    Load alert configuration from JSON file.

    Args:
        config_file (str): Path to configuration file

    Returns:
        dict: Alert configuration
    """
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
        logger.info(f"Loaded alert configuration from {config_file}")
        return config
    except FileNotFoundError:
        logger.error(f"Configuration file not found: {config_file}")
        return None
    except json.JSONDecodeError as e:
        logger.error(f"Error parsing configuration file: {str(e)}")
        return None


def create_sample_config(output_file='alert_config.json'):
    """
    Create a sample alert configuration file.

    Args:
        output_file (str): Path to output file
    """
    sample_config = {
        "alerts": [
            {
                "coin": "Bitcoin",
                "type": "price_above",
                "threshold": 50000,
                "enabled": True
            },
            {
                "coin": "Bitcoin",
                "type": "price_below",
                "threshold": 30000,
                "enabled": True
            },
            {
                "coin": "Ethereum",
                "type": "price_change_percent",
                "threshold": 5,
                "enabled": True
            }
        ],
        "notifications": {
            "console": True,
            "file": True,
            "file_path": "alerts.log",
            "email": False,
            "email_config": {
                "smtp_server": "smtp.gmail.com",
                "smtp_port": 587,
                "sender_email": "your-email@gmail.com",
                "sender_password": "your-app-password",
                "recipient_email": "recipient@example.com"
            }
        },
        "forecast_alerts": {
            "enabled": True,
            "threshold_percent": 10,
            "check_volatility": True
        }
    }

    with open(output_file, 'w') as f:
        json.dump(sample_config, f, indent=2)

    logger.info(f"Sample configuration created: {output_file}")
    print(f"\nSample alert configuration created: {output_file}")
    print("Edit this file to customize your alerts.")


def monitor_price_data(data_file, alert_manager, coin='Cryptocurrency', check_interval_days=1):
    """
    Monitor price data and trigger alerts.

    Args:
        data_file (str): Path to CSV file with price data
        alert_manager (AlertManager): Alert manager instance
        coin (str): Cryptocurrency name
        check_interval_days (int): Days between checks
    """
    try:
        df = pd.read_csv(data_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])

        logger.info(f"Monitoring {len(df)} price records for {coin}")
        logger.info(f"Price range: ${df['price'].min():,.2f} - ${df['price'].max():,.2f}")

        current_price = df['price'].iloc[-1]
        logger.info(f"Current {coin} price: ${current_price:,.2f}")

        return current_price

    except Exception as e:
        logger.error(f"Error monitoring price data: {str(e)}")
        return None


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Cryptocurrency Price Alert System'
    )
    parser.add_argument(
        '--data',
        type=str,
        help='Path to CSV file with price data'
    )
    parser.add_argument(
        '--coin',
        type=str,
        default='Cryptocurrency',
        help='Cryptocurrency name (default: Cryptocurrency)'
    )
    parser.add_argument(
        '--price-above',
        type=float,
        help='Alert if price goes above this value'
    )
    parser.add_argument(
        '--price-below',
        type=float,
        help='Alert if price goes below this value'
    )
    parser.add_argument(
        '--forecast-file',
        type=str,
        help='Path to CSV file with forecast data'
    )
    parser.add_argument(
        '--forecast-threshold',
        type=float,
        default=10,
        help='Forecast change percentage threshold for alerts (default: 10)'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to alert configuration JSON file'
    )
    parser.add_argument(
        '--create-config',
        action='store_true',
        help='Create a sample configuration file and exit'
    )
    parser.add_argument(
        '--log-file',
        type=str,
        default='alerts.log',
        help='Path to alert log file (default: alerts.log)'
    )
    parser.add_argument(
        '--no-console',
        action='store_true',
        help='Disable console notifications'
    )

    args = parser.parse_args()

    try:
        # Create sample config and exit
        if args.create_config:
            create_sample_config()
            return

        # Initialize notifiers
        notifiers = []

        if not args.no_console:
            notifiers.append(ConsoleNotifier())

        notifiers.append(FileNotifier(args.log_file))

        # Initialize alert manager
        alert_manager = AlertManager(notifiers)

        # Load configuration file if provided
        if args.config:
            config = load_alert_config(args.config)
            if not config:
                logger.error("Failed to load configuration. Exiting.")
                sys.exit(1)
            # TODO: Process configuration and set up alerts
            logger.info("Configuration loaded (processing not yet implemented)")

        # Monitor current price
        if args.data:
            current_price = monitor_price_data(
                args.data,
                alert_manager,
                args.coin
            )

            if current_price is None:
                sys.exit(1)

            # Check price thresholds
            if args.price_above:
                alert_manager.check_price_threshold(
                    current_price,
                    args.price_above,
                    AlertType.PRICE_ABOVE,
                    args.coin
                )

            if args.price_below:
                alert_manager.check_price_threshold(
                    current_price,
                    args.price_below,
                    AlertType.PRICE_BELOW,
                    args.coin
                )

            # Check forecast if provided
            if args.forecast_file:
                try:
                    forecast_df = pd.read_csv(args.forecast_file)
                    if 'price' in forecast_df.columns:
                        forecast_prices = forecast_df['price'].tolist()
                        alert_manager.check_forecast_alert(
                            current_price,
                            forecast_prices,
                            args.coin,
                            args.forecast_threshold
                        )
                except Exception as e:
                    logger.error(f"Error loading forecast file: {str(e)}")

        # Summary
        logger.info(f"\n=== Alert Summary ===")
        logger.info(f"Total alerts triggered: {len(alert_manager.triggered_alerts)}")

        if alert_manager.triggered_alerts:
            logger.info("\nTriggered alerts:")
            for alert in alert_manager.triggered_alerts:
                logger.info(f"  - {alert['title']} at {alert['timestamp']}")

    except KeyboardInterrupt:
        logger.info("\nOperation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
