# Bitcoin Price Prediction using ARIMA

A time series forecasting project that predicts Bitcoin prices using the ARIMA (AutoRegressive Integrated Moving Average) statistical model.

## Overview

This project analyzes historical Bitcoin price data and generates short-term price forecasts using statistical time series analysis. The implementation includes:

- Time series stationarity testing (Augmented Dickey-Fuller test)
- Data differencing for non-stationary series
- ARIMA/SARIMAX model training
- 7-day price forecasting
- Visualization of historical trends and predictions

## Features

- **Automated Stationarity Testing**: Uses ADF test to determine if differencing is needed
- **Visual Analysis**: Generates plots for both historical data and forecasts
- **Statistical Modeling**: Implements SARIMAX model with configurable parameters
- **Detailed Model Summary**: Outputs comprehensive model statistics and diagnostics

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

### Quick Start

1. Fetch Bitcoin historical data (using the included data fetcher):
```bash
# Option 1: Fetch real data from CoinGecko API (free, no API key required)
python get_data.py --days 365

# Option 2: Generate sample data for testing
python get_data.py --sample --days 90
```

2. Run the forecasting model:
```bash
# Basic forecast (7 days)
python arima.py

# With validation and custom parameters
python arima.py --validate --forecast-days 14 --order 2 1 2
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
├── arima.py                      # Main forecasting script (refactored with CLI)
├── get_data.py                   # Data acquisition script (CoinGecko API)
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License
└── README.md                     # Project documentation
```

## Features Implemented

- [x] Command-line arguments for customizable parameters
- [x] Train/test split with performance metrics (RMSE, MAE, MAPE)
- [x] Data acquisition module (CoinGecko API + sample data generator)
- [x] Comprehensive error handling and logging
- [x] Function-based code organization
- [x] Plot saving functionality

## Future Enhancements

- [ ] Automated parameter optimization (Grid Search for optimal p,d,q)
- [ ] Support for multiple cryptocurrencies
- [ ] Web dashboard for interactive forecasting
- [ ] Model persistence and reloading
- [ ] Confidence intervals for forecasts
- [ ] Multiple model comparison (ARIMA, LSTM, Prophet)
- [ ] Real-time data streaming and forecasting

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
