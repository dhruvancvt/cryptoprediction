# Cryptocurrency Price Prediction & Alert System

A comprehensive cryptocurrency analysis platform that supports multiple coins with ARIMA time series forecasting, price alerts, and comparative analysis.

## Overview

This project provides a complete suite of tools for cryptocurrency price analysis and forecasting. It supports Bitcoin, Ethereum, and many other cryptocurrencies with statistical time series analysis, automated alerts, and multi-coin comparative analysis.

**Key Capabilities:**
- Time series stationarity testing (Augmented Dickey-Fuller test)
- Data differencing for non-stationary series
- ARIMA/SARIMAX model training with customizable parameters
- Multi-cryptocurrency support (15+ popular coins)
- Price and forecast alert system
- Multi-coin comparative analysis
- Automated data fetching from CoinGecko API
- Visualization of historical trends and predictions

## Features

### Core Forecasting
- **Automated Stationarity Testing**: Uses ADF test to determine if differencing is needed
- **Visual Analysis**: Generates plots for both historical data and forecasts
- **Statistical Modeling**: Implements SARIMAX model with configurable parameters
- **Detailed Model Summary**: Outputs comprehensive model statistics and diagnostics
- **Train/Test Validation**: Performance metrics (RMSE, MAE, MAPE)

### Multi-Coin Support
- **15+ Cryptocurrencies**: Bitcoin, Ethereum, Cardano, Solana, XRP, and more
- **Batch Data Fetching**: Download data for multiple coins at once
- **Comparative Analysis**: Side-by-side coin comparisons
- **Normalized Visualizations**: Compare coins with different price ranges

### Alert System
- **Price Threshold Alerts**: Alert when price goes above/below thresholds
- **Forecast Alerts**: Alert on predicted significant price changes
- **Volatility Alerts**: Detect high volatility predictions
- **Multiple Notification Methods**: Console, file logging, email (optional)
- **Configurable Alerts**: JSON-based alert configuration

## Requirements

- Python 3.8+
- pandas
- matplotlib
- seaborn
- statsmodels
- numpy
- requests

## Installation

1. Clone the repository:
```bash
git clone https://github.com/dhruvancvt/cryptoprediction.git
cd cryptoprediction
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start (Single Cryptocurrency)

1. Fetch historical data:
```bash
# Fetch Bitcoin data
python get_data.py --coin bitcoin --days 365

# Fetch Ethereum data
python get_data.py --coin ethereum --days 365

# List all available coins
python get_data.py --list-coins

# Generate sample data for testing
python get_data.py --coin bitcoin --sample --days 90
```

2. Run forecasting:
```bash
# Basic forecast (7 days)
python arima.py --data bitcoin_historical_data.csv --coin-name Bitcoin

# With validation and custom parameters
python arima.py --data ethereum_historical_data.csv --coin-name Ethereum \
    --validate --forecast-days 14 --order 2 1 2
```

### Multi-Cryptocurrency Analysis

1. Fetch data for multiple coins:
```bash
# Download data for multiple cryptocurrencies at once
python get_data.py --multiple bitcoin ethereum cardano solana --days 365 --output-dir data
```

2. Run comparative analysis:
```bash
# Analyze multiple coins and generate comparison reports
python multi_coin_analysis.py --coins bitcoin ethereum solana \
    --data-dir data --output-dir output --forecast-days 7

# Enable alerts for significant changes
python multi_coin_analysis.py --coins bitcoin ethereum cardano \
    --enable-alerts --alert-threshold 10
```

### Price Alerts

1. Create alert configuration:
```bash
# Generate a sample alert configuration file
python alerts.py --create-config
```

2. Monitor prices and forecasts:
```bash
# Check price thresholds
python alerts.py --data bitcoin_historical_data.csv --coin Bitcoin \
    --price-above 50000 --price-below 30000

# Monitor forecast for significant changes
python alerts.py --data bitcoin_historical_data.csv --coin Bitcoin \
    --forecast-file forecasts.csv --forecast-threshold 15

# Use configuration file
python alerts.py --config alert_config.json
```

### Advanced Usage

The refactored `arima.py` script supports many command-line options:

```bash
python arima.py --help
```

Available options:
- `--data PATH`: Path to CSV file (default: bitcoin_historical_data.csv)
- `--forecast-days N`: Number of days to forecast (default: 7)
- `--order p d q`: ARIMA parameters (default: 1 1 1)
- `--validate`: Perform train/test split validation with metrics
- `--test-size FLOAT`: Test set proportion (default: 0.2)
- `--no-plot`: Disable interactive plots
- `--save-plots DIR`: Save plots to directory instead of displaying

### Examples

Forecast 30 days with validation:
```bash
python arima.py --forecast-days 30 --validate
```

Use custom ARIMA parameters and save plots:
```bash
python arima.py --order 2 1 3 --save-plots ./output
```

Fetch 2 years of data and forecast:
```bash
python get_data.py --days 730
python arima.py --data bitcoin_historical_data.csv --forecast-days 14

### Data Format

Your CSV file should look like this:
```csv
timestamp,price
2024-01-01,42000.50
2024-01-02,42150.75
2024-01-03,41980.25
...
```

## Model Details

The project uses a SARIMAX model with the following default parameters:
- **p** (AR order): 1
- **d** (Differencing order): 1
- **q** (MA order): 1

These parameters can be adjusted in the code based on your data characteristics.

## Output

The script generates:

1. **Historical Price Plot**: Visualization of Bitcoin price trends over time
2. **Stationarity Test Results**: ADF test statistics and p-values
3. **Forecast Plot**: Actual vs predicted prices for the next 7 days
4. **Model Summary**: Detailed statistical output including:
   - Coefficients
   - Standard errors
   - P-values
   - Information criteria (AIC, BIC)

## Project Structure

```
cryptoprediction/
├── arima.py                      # Single cryptocurrency forecasting (ARIMA)
├── get_data.py                   # Data acquisition for any cryptocurrency
├── alerts.py                     # Price and forecast alert system
├── multi_coin_analysis.py        # Multi-cryptocurrency analysis & comparison
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License
└── README.md                     # Project documentation
```

## Scripts Overview

### arima.py
Main ARIMA forecasting script for single cryptocurrencies.

**Key Features:**
- Customizable ARIMA parameters (p, d, q)
- Train/test split validation
- Performance metrics (RMSE, MAE, MAPE)
- Automated stationarity testing
- Plot saving functionality

**Usage:**
```bash
python arima.py --data bitcoin_historical_data.csv --coin-name Bitcoin \
    --validate --forecast-days 14 --save-plots output/
```

### get_data.py
Cryptocurrency data acquisition tool supporting 15+ coins.

**Key Features:**
- Fetch real-time data from CoinGecko API (free, no API key)
- Support for Bitcoin, Ethereum, Cardano, Solana, XRP, and more
- Batch download multiple coins
- Generate synthetic sample data for testing
- List available cryptocurrencies

**Usage:**
```bash
# Single coin
python get_data.py --coin ethereum --days 730

# Multiple coins
python get_data.py --multiple bitcoin ethereum solana --output-dir data

# List coins
python get_data.py --list-coins
```

### alerts.py
Comprehensive price monitoring and alert system.

**Key Features:**
- Price threshold alerts (above/below)
- Forecast-based alerts (predicted changes)
- Volatility detection
- Multiple notification methods (console, file, email)
- JSON configuration file support

**Usage:**
```bash
# Create config
python alerts.py --create-config

# Monitor price
python alerts.py --data bitcoin_historical_data.csv --coin Bitcoin \
    --price-above 50000 --price-below 30000
```

### multi_coin_analysis.py
Analyze and compare multiple cryptocurrencies simultaneously.

**Key Features:**
- Batch ARIMA forecasting for multiple coins
- Normalized price comparison charts
- Individual forecast plots for each coin
- Detailed analysis reports
- Forecast export to CSV
- Integrated alert system

**Usage:**
```bash
python multi_coin_analysis.py --coins bitcoin ethereum cardano \
    --data-dir data --output-dir output --enable-alerts
```

## Features Implemented

### Core Functionality
- [x] Command-line arguments for customizable parameters
- [x] Train/test split with performance metrics (RMSE, MAE, MAPE)
- [x] Data acquisition module (CoinGecko API + sample data generator)
- [x] Comprehensive error handling and logging
- [x] Function-based code organization
- [x] Plot saving functionality

### Multi-Coin Support (NEW!)
- [x] Support for 15+ cryptocurrencies (Bitcoin, Ethereum, Cardano, Solana, etc.)
- [x] Batch data fetching for multiple coins
- [x] Multi-coin comparative analysis
- [x] Normalized price comparison charts
- [x] Coin-specific ARIMA model parameters

### Alert System (NEW!)
- [x] Price threshold alerts (above/below)
- [x] Forecast-based alerts (predicted changes)
- [x] Volatility detection alerts
- [x] Multiple notification methods (console, file logging, email support)
- [x] JSON configuration file support
- [x] Alert history logging

### Analysis & Reporting (NEW!)
- [x] Multi-cryptocurrency comparison reports
- [x] Forecast export to CSV
- [x] Detailed text-based analysis reports
- [x] Visual forecast comparisons
- [x] Performance ranking by predicted gains

## Supported Cryptocurrencies

The system currently supports 15+ popular cryptocurrencies including:

- Bitcoin (BTC)
- Ethereum (ETH)
- Cardano (ADA)
- Solana (SOL)
- Ripple (XRP)
- Polkadot (DOT)
- Dogecoin (DOGE)
- Avalanche (AVAX)
- Chainlink (LINK)
- Polygon (MATIC)
- Litecoin (LTC)
- Binance Coin (BNB)
- Uniswap (UNI)
- Stellar (XLM)
- Monero (XMR)

Use `python get_data.py --list-coins` to see the complete list. Any cryptocurrency available on CoinGecko can be used by providing its coin ID.

## Future Enhancements

- [ ] Automated parameter optimization (Grid Search for optimal p,d,q)
- [ ] Web dashboard for interactive forecasting
- [ ] Model persistence and reloading
- [ ] Confidence intervals for forecasts
- [ ] Multiple model comparison (ARIMA, LSTM, Prophet)
- [ ] Real-time data streaming and forecasting
- [ ] Telegram/Slack alert integration
- [ ] Portfolio tracking and alerts
- [ ] Technical indicators integration

## Example Workflows

### Workflow 1: Quick Bitcoin Forecast
```bash
# 1. Get Bitcoin data
python get_data.py --coin bitcoin --days 365

# 2. Run forecast with validation
python arima.py --data bitcoin_historical_data.csv --coin-name Bitcoin \
    --validate --forecast-days 7

# 3. Set up alerts
python alerts.py --data bitcoin_historical_data.csv --coin Bitcoin \
    --price-above 50000 --price-below 30000
```

### Workflow 2: Multi-Coin Portfolio Analysis
```bash
# 1. Fetch data for portfolio coins
python get_data.py --multiple bitcoin ethereum cardano solana polkadot \
    --days 365 --output-dir data

# 2. Run comparative analysis with alerts
python multi_coin_analysis.py --coins bitcoin ethereum cardano solana polkadot \
    --data-dir data --output-dir reports --forecast-days 14 \
    --enable-alerts --alert-threshold 15

# 3. Check the reports directory for:
#    - price_comparison.png (normalized price chart)
#    - forecast_comparison.png (individual forecasts)
#    - analysis_report.txt (detailed text report)
#    - forecasts.csv (exportable forecast data)
```

### Workflow 3: Custom Alert Configuration
```bash
# 1. Create alert configuration template
python alerts.py --create-config

# 2. Edit alert_config.json with your preferences

# 3. Run alerts using configuration
python alerts.py --config alert_config.json
```

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This tool is for educational and research purposes only. Cryptocurrency markets are highly volatile and unpredictable. Do not use these predictions for actual trading or investment decisions without proper risk assessment and professional financial advice.

## Author

Created by [dhruvancvt](https://github.com/dhruvancvt)

## Acknowledgments

- Built with [statsmodels](https://www.statsmodels.org/) time series analysis library
- Data visualization powered by [matplotlib](https://matplotlib.org/) and [seaborn](https://seaborn.pydata.org/)
