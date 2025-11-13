
from flask import Flask, render_template, request
import torch
import torch.nn as nn
import pandas as pd
import joblib

app = Flask(__name__)

class MHWModel(nn.Module):
    def __init__(self):
        super(MHWModel, self).__init__()
        self.fc1 = nn.Linear(6, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 8)
        self.output = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.output(x))
        return x

model = MHWModel()
model.load_state_dict(torch.load("Mhw_model_weights.pth"))
model.eval()
scaler = joblib.load("Mhw_scaler.pkl")

location_mapping = {
    'Red Sea': 0  # Add real mappings here
}

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            location = request.form['location']
            sst = float(request.form['sst'])
            ph = float(request.form['ph'])
            species = int(request.form['species'])
            month = int(request.form['month'])
            day_of_year = int(request.form['dayofyear'])

            if location in location_mapping:
                location_encoded = location_mapping[location]
            else:
                location_encoded = 0

            features = pd.DataFrame([[location_encoded, sst, ph, species, month, day_of_year]],
                                    columns=['Location', 'SST (°C)', 'pH Level', 'Species Observed', 'Month', 'DayOfYear'])
            features_scaled = scaler.transform(features)
            input_tensor = torch.tensor(features_scaled, dtype=torch.float32)

            with torch.no_grad():
                output = model(input_tensor).item()
                prediction = "Marine Heatwave is likely to occur." if output > 0.5 else "No Marine Heatwave expected."

        except Exception as e:
            error = str(e)

    return render_template("index.html", prediction=prediction, error=error)

if __name__ == '__main__':
    app.run(debug=True)
