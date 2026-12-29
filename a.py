import pandas as pd
import joblib


d=pd.read_csv('Steel_industry_data.csv')
print(d.head())
print(d.isnull().sum())
d.info()
print(d['WeekStatus'].unique())
df={'Weekday':0, 'Weekend':1}
d['WeekStatus']=d['WeekStatus'].map(df)
print(d["Day_of_week"].unique())
dff={'Monday':0, 'Tuesday':1, 'Wednesday':2, 'Thursday':3, 'Friday':4, 'Saturday':5, 'Sunday':6}
d["Day_of_week"]=d["Day_of_week"].map(dff)
d["day_of_week"] = d["Day_of_week"]
d = d.drop(columns=["Day_of_week"])
print(d["Load_Type"].unique())
dfff={'Light_Load':0, 'Medium_Load':1, 'Maximum_Load':2}
d["Load_Type"]=d["Load_Type"].map(dfff)
print(d[["WeekStatus", "day_of_week", "Load_Type"]].isnull().sum())

d['date']=pd.to_datetime(
    d['date'],
    format='%d/%m/%Y %H:%M'

)
# 3. Readings ko purani se nayi date/time ke order mein rakho
d = d.sort_values("date").reset_index(drop=True)

# 4. Date/time se hour aur weekday nikalo
d["hour"] = d["date"].dt.hour

# 5. Purani Usage_kWh readings ko features banao
# Is dataset mein har row ka gap 15 minute hai
d["usage_15_min_ago"] = d["Usage_kWh"].shift(1)
d["usage_30_min_ago"] = d["Usage_kWh"].shift(2)
d["usage_45_min_ago"] = d["Usage_kWh"].shift(3)
d["usage_1_hour_ago"] = d["Usage_kWh"].shift(4)
d["usage_24_hours_ago"] = d["Usage_kWh"].shift(96)

# 6. Agli 15-minute reading ko prediction ka target banao
d["next_usage"] = d["Usage_kWh"].shift(-1)

# Agli reading ka date/time—graph ke x-axis ke liye
d["target_time"] = d["date"].shift(-1)

# 7. Jahan purani reading ya next usage nahi hai, woh rows hatao
d = d.dropna().copy()

# 8. Check karo ki columns sahi bane
print(d[[
    "date",
    "Usage_kWh",
    "hour",
    "day_of_week",
    "usage_15_min_ago",
    "usage_1_hour_ago",
    "usage_24_hours_ago",
    "next_usage",
    "target_time"
]].head())
d.info()

#ab model train karan hai
from sklearn.model_selection import train_test_split
#x aur y banane se pahle data ko naye order me rakha hai
d = d.sort_values("date").reset_index(drop=True)
y = d["next_usage"]
x = d.drop(
    columns=["next_usage", "date", "target_time"]
)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,shuffle=False)

# #importing random forest
# from sklearn.ensemble import RandomForestRegressor
# model=RandomForestRegressor(n_estimators=70,random_state=42)
# model.fit(x_train,y_train)
# prediction=model.predict(x_test)
# print(prediction)
# print("Predicted:", prediction[:10])
# print("Actual:   ", y_test.iloc[:10].to_list())

# #model testing
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# mae=mean_absolute_error(y_test,prediction)
# mse=mean_squared_error(y_test,prediction)

# #baseline :agle interval ka usages or abhi ke useges ko compare
# baseline_prediction=x_test['Usage_kWh']
# baseline_mae=mean_absolute_error(y_test,baseline_prediction)
# baseline_mse=mean_squared_error(y_test,baseline_prediction)

# print(f'Test readings: {len(y_test)}')
# print(f'Model MAE: {mae:.2f}kWh')
# print(f'ModelMSE: {mse:.2f}')
# print(f'Baseline MAE: {baseline_mae:.2f}')
# print(f'Baseline MSE: {baseline_mse:.2f}')

# from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# parameter_grid = {
#     "n_estimators": [50, 100],
#     "max_depth": [10, 20, None],
#     "min_samples_split": [2, 5],
#     "min_samples_leaf": [1, 4]
# }

# time_split = TimeSeriesSplit(n_splits=3)

# search = GridSearchCV(
#     RandomForestRegressor(random_state=42),
#     parameter_grid,
#     cv=time_split,
#     scoring="neg_mean_absolute_error",
#     n_jobs=1,
#     verbose=2
# )

# # Tuning sirf training data par
# search.fit(x_train, y_train)

# # Tuning se mila best model test data par prediction karega
# best_model = search.best_estimator_
# prediction = best_model.predict(x_test)
# # Test data ke actual aur predicted usage ko jodna
# error_table = pd.DataFrame({
#     "actual": y_test.to_numpy(),
#     "predicted": prediction
# })

# # Har reading ki absolute error
# error_table["absolute_error"] = (
#     error_table["actual"] - error_table["predicted"]
# ).abs()

# # Test data ke top 25% usage ko high-usage group maanna
# cutoff = error_table["actual"].quantile(0.75)
# high_usage = error_table[error_table["actual"] >= cutoff]
# other_usage = error_table[error_table["actual"] < cutoff]

# print(f"\nHigh-usage cutoff: {cutoff:.2f} kWh")
# print(f"High-usage MAE: {high_usage['absolute_error'].mean():.2f} kWh")
# print(f"Baaki readings MAE: {other_usage['absolute_error'].mean():.2f} kWh")
# # Tuned model ke scores
# mae = mean_absolute_error(y_test, prediction)
# mse = mean_squared_error(y_test, prediction)

# # Baseline: agle interval ka usage = abhi ka usage
# baseline_prediction = x_test["Usage_kWh"]
# baseline_mae = mean_absolute_error(y_test, baseline_prediction)
# baseline_mse = mean_squared_error(y_test, baseline_prediction)

# print("Best settings:", search.best_params_)
# print(f"Best validation MAE: {-search.best_score_:.2f} kWh")
# print(f"Test readings: {len(y_test)}")
# print(f"Model MAE: {mae:.2f} kWh")
# print(f"Model MSE: {mse:.2f} kWh²")
# print(f"Baseline MAE: {baseline_mae:.2f} kWh")
# print(f"Baseline MSE: {baseline_mse:.2f} kWh²")

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Pehle GridSearchCV se mili best settings
best_settings = {
    "n_estimators": 100,
    "max_depth": 20,
    "min_samples_split": 2,
    "min_samples_leaf": 4
}

# Ek final Random Forest train karna; GridSearchCV nahi chalega
best_model = RandomForestRegressor(
    **best_settings,
    random_state=42
)
best_model.fit(x_train, y_train)
prediction = best_model.predict(x_test)

# Trained model aur required input-column order ko reusable file mein save karna
joblib.dump(
    {"model": best_model, "features": list(x_train.columns)},
    "steel_usage_model.joblib"
)

# Baseline: current usage ko agle interval ka estimate maanna
baseline_prediction = x_test["Usage_kWh"]

# Overall scores
model_mae = mean_absolute_error(y_test, prediction)
model_mse = mean_squared_error(y_test, prediction)
baseline_mae = mean_absolute_error(y_test, baseline_prediction)
baseline_mse = mean_squared_error(y_test, baseline_prediction)

# Actual usage ke top 25% ko high-usage group maanna
cutoff = y_test.quantile(0.75)
high_mask = y_test >= cutoff
other_mask = ~high_mask

model_high_mae = mean_absolute_error(
    y_test[high_mask],
    prediction[high_mask.to_numpy()]
)
baseline_high_mae = mean_absolute_error(
    y_test[high_mask],
    baseline_prediction[high_mask]
)

model_other_mae = mean_absolute_error(
    y_test[other_mask],
    prediction[other_mask.to_numpy()]
)
baseline_other_mae = mean_absolute_error(
    y_test[other_mask],
    baseline_prediction[other_mask]
)

# Results
print("Settings from completed GridSearch:", best_settings)
print(f"Test readings: {len(y_test)}")
print(f"Model MAE: {model_mae:.2f} kWh")
print(f"Model MSE: {model_mse:.2f} kWh²")
print(f"Baseline MAE: {baseline_mae:.2f} kWh")
print(f"Baseline MSE: {baseline_mse:.2f} kWh²")

print(f"\nHigh-usage cutoff: {cutoff:.2f} kWh")
print(f"High-usage model MAE: {model_high_mae:.2f} kWh")
print(f"High-usage baseline MAE: {baseline_high_mae:.2f} kWh")
print(f"Other-readings model MAE: {model_other_mae:.2f} kWh")
print(f"Other-readings baseline MAE: {baseline_other_mae:.2f} kWh")
