# Heart Disease Prediction Web Application

This is a web-based application that predicts the likelihood of heart disease based on various medical attributes using machine learning.

## Features

- User-friendly web interface
- Real-time predictions using machine learning
- Responsive design for all devices
- Detailed information about heart disease
- Contact form for inquiries

## Technical Stack

- Frontend: HTML, CSS, JavaScript, Bootstrap 5
- Backend: Python, Flask
- Machine Learning: scikit-learn
- Dataset: UCI Heart Disease Dataset

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd heart-disease-predictor
```

2. Create a virtual environment and activate it:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install the required packages:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
python app.py
```

5. Open your web browser and navigate to `http://localhost:5000`

## Project Structure

```
heart-disease-predictor/
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── images/
├── templates/
│   ├── index.html
│   ├── predict.html
│   ├── about.html
│   └── contact.html
├── model/
│   └── model.pkl
├── app.py
├── requirements.txt
└── README.md
```

## Usage

1. Navigate to the prediction page
2. Fill in the required medical information
3. Click "Predict" to get the result
4. View the prediction and probability of heart disease

## Model Information

The machine learning model used in this application is a Random Forest Classifier trained on the UCI Heart Disease dataset. The model considers various factors including:

- Age and Gender
- Blood Pressure
- Cholesterol Levels
- ECG Results
- And other relevant medical attributes

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This application is for educational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment.
