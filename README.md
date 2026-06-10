# Diabetes Prediction App

A machine learning-powered web application for real-time diabetes risk classification using Gradient Boosting Machine (GBM) algorithms.

## Overview

This project implements a sophisticated diabetes risk prediction system that analyzes patient health metrics to provide accurate diagnostic predictions. The application combines advanced machine learning techniques with an intuitive web interface to make diabetes risk assessment accessible to healthcare professionals and patients.

## Features

- **Advanced ML Model**: Gradient Boosting Machine (GBM) for high-accuracy predictions
- **Real-time Predictions**: Instant risk classification based on patient health metrics
- **User-Friendly Web Interface**: Intuitive HTML-based application for easy interaction
- **Data-Driven Insights**: Comprehensive analysis of health indicators
- **Production-Ready**: Fully deployed web application

## Technology Stack

- **Machine Learning**: Gradient Boosting Machine (GBM)
- **Notebooks**: Jupyter Notebooks (96.6%)
- **Frontend**: HTML (1.8%)
- **Backend/Data Processing**: Python (1.6%)

## Project Structure

```
diabetes-prediction-app/
├── notebooks/              # Jupyter notebooks for model development and analysis
├── static/                 # HTML and web interface files
├── app.py                  # Main application entry point
└── README.md              # This file
```

## Getting Started

### Prerequisites

- Python 3.7+
- pip or conda package manager
- Jupyter Notebook (optional, for development)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/MuhamedEminKrd/diabetes-prediction-app.git
cd diabetes-prediction-app
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python app.py
```

4. Open your browser and navigate to:
```
http://localhost:5000
```

## Usage

1. **Input Patient Data**: Enter the required health metrics in the web interface
2. **Get Prediction**: Click the predict button to receive risk classification
3. **View Results**: The application displays the diabetes risk prediction result

## Model Details

The prediction model uses Gradient Boosting Machine (GBM) algorithm which:
- Handles non-linear relationships in health data
- Provides robust predictions with high accuracy
- Captures complex interactions between health metrics
- Reduces overfitting through ensemble learning

### Typical Input Features

- Age
- Gender
- BMI (Body Mass Index)
- Blood Pressure
- Glucose Level
- Insulin Level
- Skin Thickness
- Diabetes Pedigree Function

## Performance

The GBM model has been trained and evaluated on comprehensive health datasets to ensure reliable and accurate predictions for diabetes risk classification.

## Development

### Exploring the Models

Open the Jupyter notebooks to explore:
- Data preprocessing and exploration
- Feature engineering techniques
- Model training and optimization
- Performance evaluation and metrics

```bash
jupyter notebook
```

## Deployment

The application is fully deployed as a web application with:
- RESTful API endpoints for predictions
- HTML interface for user interaction
- Real-time processing capabilities

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is available under the MIT License. See LICENSE file for details.

## Contact & Support

For questions or support regarding this project, please open an issue on the GitHub repository.

## Disclaimer

This application is designed to assist in diabetes risk assessment and should not be used as a substitute for professional medical advice. Always consult with healthcare professionals for medical diagnosis and treatment decisions.

---

**Note**: This application uses machine learning models trained on historical health data. Predictions should be interpreted by qualified healthcare professionals.
