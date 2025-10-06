"""
Created on Sun Oct  5 19:42:26 2025

@author: Waseem Raza IES
"""

# %% SEC 1: Library Imports

import os
import time
import datetime
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from mpl_toolkits.basemap import Basemap
from sklearn.model_selection import GridSearchCV, train_test_split
from keras.models import Sequential
from keras.layers import Dense
from scikeras.wrappers import KerasClassifier


os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


# %% SEC 2: Data Loading and Preprocessing
# %%% SubSec: Load Data

# Load the earthquake data using whitespace as delimiter
data = pd.read_csv("Earthquake_Data.csv", delim_whitespace=True)
print("First few rows of the loaded data:")
print(data.head())
print("Column names in the loaded data:")
print(data.columns)

# %%% SubSec: Select Relevant Columns

# Select only the columns needed for analysis
data = data[['Date(YYYY/MM/DD)', 'Time', 'Latitude', 'Longitude', 'Depth', 'Mag']]
print("Selected columns:")
print(data.head())

# %%% SubSec: Create Timestamp Column

# Combine Date and Time columns into a single datetime string
datetime_str = data['Date(YYYY/MM/DD)'] + ' ' + data['Time']

# Parse using pandas to_datetime (handles subsecond and pre-1970 dates)
data['Timestamp'] = pd.to_datetime(datetime_str, format='%Y/%m/%d %H:%M:%S.%f', errors='coerce')

# Remove rows where parsing failed
data = data.dropna(subset=['Timestamp'])

# Convert to POSIX timestamp (seconds since epoch, float)
data['Timestamp'] = data['Timestamp'].astype('int64') // 10**9

print("Data after timestamp processing:")
print(data.head())

# %%% SubSec: Clean Data
# Drop rows with invalid timestamps and remove original Date/Time columns
final_data = data.drop(['Date(YYYY/MM/DD)', 'Time'], axis=1)
final_data = final_data[final_data.Timestamp != 'ValueError']
print("Data after timestamp processing:")
print(final_data.head())
# breakpoint()

# %% SEC 3: Data Visualization
# %%% SubSec: Plot Earthquake Locations on Map
# Plot earthquake locations on a world map using Basemap

m = Basemap(projection='mill', llcrnrlat=-80, urcrnrlat=80, llcrnrlon=-180, urcrnrlon=180, lat_ts=20, resolution='c')

longitudes = final_data["Longitude"].tolist()
latitudes = final_data["Latitude"].tolist()
x, y = m(longitudes, latitudes)

fig = plt.figure(figsize=(12,10), dpi=300)
plt.title("All Affected Areas (Earthquake Locations)")
m.plot(x, y, "o", markersize=2, color='blue')
m.drawcoastlines()
m.fillcontinents(color='coral', lake_color='aqua')
m.drawmapboundary()
m.drawcountries()
plt.show()

# %% SEC 4: Feature Engineering and Data Splitting

# %%% SubSec: Prepare Features and Targets
# Prepare features (X) and targets (y) for model training
X = final_data[['Timestamp', 'Latitude', 'Longitude']]
# y = final_data[['Mag', 'Depth']]
y = final_data[['Mag']]

# %%% SubSec: Train/Test Split
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train/Test split shapes:", X_train.shape, X_test.shape, y_train.shape, y_test.shape)

# %% SEC 5: Model Building and Hyperparameter Tuning
# %%% SubSec: Define Model Creation Function

# # Define a function to create a Keras model (for use in GridSearchCV)
# def create_model(neurons, activation, optimizer, loss):
#     model = Sequential()
#     model.add(Dense(neurons, activation=activation, input_shape=(3,)))
#     model.add(Dense(neurons, activation=activation))
#     model.add(Dense(2, activation='softmax'))
#     model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
#     return model

from scikeras.wrappers import KerasRegressor

def create_model(neurons, activation, optimizer, loss):
    model = Sequential()
    model.add(Dense(neurons, activation=activation, input_shape=(3,)))
    model.add(Dense(neurons, activation=activation))
    model.add(Dense(1, activation='linear'))  # 1 output for regression
    model.compile(optimizer=optimizer, loss=loss, metrics=['mae'])
    return model

model = KerasRegressor(model=create_model, verbose=0)


# %%% SubSec: Hyperparameter Grid and Grid Search

# Set up hyperparameter grid for tuning and perform grid search
neurons     = [16]
batch_size  = [10]
epochs      = [10]
activation  = ['sigmoid', 'relu']
optimizer   = ['SGD', 'Adadelta']
loss = ['squared_hinge']

# When using scikeras.wrappers.KerasClassifier with GridSearchCV:
param_grid = dict(
    model__neurons=neurons,
    model__activation=activation,
    model__optimizer=optimizer,
    model__loss=['mse'],  # Use regression loss
    batch_size=batch_size,
    epochs=epochs
)

# model = KerasClassifier(build_fn=create_model, verbose=0)
grid = GridSearchCV(estimator=model, param_grid=param_grid, n_jobs=-1)
grid_result = grid.fit(X_train, y_train)

# Print best hyperparameters and all results
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
means   = grid_result.cv_results_['mean_test_score']
stds    = grid_result.cv_results_['std_test_score']
params  = grid_result.cv_results_['params']
for mean, stdev, param in zip(means, stds, params):
    print("%f (%f) with: %r" % (mean, stdev, param))

# %% SEC 6: Final Model Training and Evaluation
# %%% SubSec: Train Final Model

# Build and train the final model using the best parameters
model = Sequential()
model.add(Dense(16, activation='relu', input_shape=(3,)))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='softmax'))

model.compile(optimizer='SGD', loss='mse', metrics=['accuracy'])
model.fit(X_train, y_train, batch_size=10, epochs=20, verbose=1, validation_data=(X_test, y_test))

# %%% SubSec: Evaluate Model

# Evaluate the model on the test set
test_loss, test_acc = model.evaluate(X_test, y_test)
print("Evaluation result on Test Data : Loss = {}, accuracy = {}".format(test_loss, test_acc))

