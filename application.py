from flask import Flask,request,jsonify,render_template,redirect
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

application = Flask(__name__)
app=application


##import standard scaler and ridge regressor
ridge_model = pickle.load(open('models/ridge.pkl','rb'))
standar_scaler = pickle.load(open('models/scaler.pkl','rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict',methods=["GET","POST"])
def predict():
    if request.method=='POST':
        temperature = float(request.form.get('temperature', 0))
        rh = float(request.form.get('rh', 0))
        wind = float(request.form.get('wind', 0))
        rain = float(request.form.get('rain', 0))
        ffmc = float(request.form.get('ffmc', 0))
        dmc = float(request.form.get('dmc', 0))
        isi = float(request.form.get('isi', 0))

        region = request.form.get('region', '')
        classes = request.form.get('classes', '')

        new_data_scaled = standar_scaler.transform([[temperature,rh,wind,rain,ffmc,dmc,isi,region,classes]])
        result = ridge_model.predict(new_data_scaled)
        return render_template('home.html',results=result[0])
    else:
        return render_template('home.html')

if __name__ == "__main__":
    app.run(debug=True)