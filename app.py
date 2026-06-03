from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load model and transformer
BASE_DIR = os.path.dirname(os.path.abspath(__name__))
model = joblib.load(os.path.join(BASE_DIR, 'diabetes_model.pkl'))
transformer = joblib.load(os.path.join(BASE_DIR, 'transformer.pkl'))

mapping_dict = {
    'never': 0,
    'former': 1,
    'ever': 1,
    'not current': 1,
    'current': 2,
    'No Info': -1
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Create a DataFrame from the incoming data
        df = pd.DataFrame([{
            'gender': data['gender'],
            'age': float(data['age']),
            'hypertension': int(data['hypertension']),
            'heart_disease': int(data['heart_disease']),
            'bmi': float(data['bmi']),
            'HbA1c_level': float(data['hba1c_level']),
            'blood_glucose_level': float(data['blood_glucose_level']),
            'smoking_history': data['smoking_history']
        }])
        
        # Apply smoking history mapping
        df['smoking_history_mapped'] = df['smoking_history'].map(mapping_dict)
        df.drop(columns=['smoking_history'], inplace=True)
        
        # Transform data
        df_transformed = transformer.transform(df)
        
        # Predict
        prediction = model.predict(df_transformed)[0]
        
        # Format response
        result_text = "diyabetsin" if prediction == 1 else "diyabet değilsiniz"
        
        # Generate explanations based on clinical rules
        explanations = []
        if prediction == 1:
            explanations.append("Modelimiz aşağıdaki faktörleri yüksek diyabet riski ile ilişkilendirdi:")
            if float(data['hba1c_level']) >= 6.5:
                explanations.append("- HbA1c seviyeniz (%.1f) yüksek (Diyabet sınırı 6.5 ve üzeridir)." % float(data['hba1c_level']))
            elif float(data['hba1c_level']) >= 5.7:
                explanations.append("- HbA1c seviyeniz (%.1f) riskli (Prediyabet/gizli şeker sınırı)." % float(data['hba1c_level']))
                
            if float(data['blood_glucose_level']) >= 126:
                explanations.append("- Kan şekeri seviyeniz (%.1f) normalin üzerinde." % float(data['blood_glucose_level']))
                
            if float(data['bmi']) >= 30:
                explanations.append("- Vücut Kitle İndeksiniz (%.1f) obezite sınırında, diyabet için büyük bir risk faktörüdür." % float(data['bmi']))
            elif float(data['bmi']) >= 25:
                explanations.append("- Vücut Kitle İndeksiniz (%.1f) fazla kilolu kategorisinde, diyabet riskini artırır." % float(data['bmi']))
                
            if int(data['hypertension']) == 1:
                explanations.append("- Hipertansiyon (yüksek tansiyon) geçmişiniz diyabet riskini tetiklemektedir.")
                
            if int(data['heart_disease']) == 1:
                explanations.append("- Kalp hastalığı geçmişiniz diyabet komplikasyonlarıyla yakından ilişkilidir.")
                
            if len(explanations) == 1:
                explanations.append("- Model, girdiğiniz kan değerleri ve demografik bilgilerin (yaş, kilo) kombinasyonunu riskli olarak sınıflandırdı.")
        else:
            explanations.append("Modelimiz aşağıdaki faktörleri sağlıklı bularak düşük risk tahmininde bulundu:")
            if float(data['hba1c_level']) < 5.7:
                explanations.append("- HbA1c seviyeniz (%.1f) tamamen normal aralıkta." % float(data['hba1c_level']))
            if float(data['blood_glucose_level']) < 100:
                explanations.append("- Kan şekeri seviyeniz (%.1f) sağlıklı referans aralığında." % float(data['blood_glucose_level']))
            if float(data['bmi']) < 25:
                explanations.append("- Vücut Kitle İndeksiniz (%.1f) ideal ve sağlıklı." % float(data['bmi']))
            if len(explanations) == 1:
                explanations.append("- Genel sağlık profiliniz ve ölçümleriniz diyabet açısından riskli bulunmadı.")
        
        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'result_text': result_text,
            'explanations': explanations
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
