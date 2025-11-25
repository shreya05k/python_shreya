from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained ML model
model = joblib.load('marks_model.pkl')

@app.route('/', methods=['GET', 'POST'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def add():
    return render_template('add.html')

@app.route('/predictmarks', methods=['POST'])
def addData():
    h = float(request.form['hours'])
    att = float(request.form['attendance'])
    
    # Predict marks using the ML model
    input_data = np.array([[h, att]])
    m = model.predict(input_data)[0]
    m=round(m,2)

    return render_template('show.html', hours=h, attendance=att, marks=m)

@app.route('/list', methods=['GET'])
def show_list():
    return 'data delivered'

if __name__ == '__main__':
    app.run(debug=True)
