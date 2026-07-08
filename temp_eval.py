import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

print('Loading data...')
df = pd.read_csv(r'c:\Users\dell\OneDrive\Desktop\Ford Prediction\ford.csv')
x = df.drop(columns=['price'], axis=1)
y = df['price']

print('Training one-hot model...')
x_one_encoded = pd.get_dummies(x, columns=['model', 'transmission', 'fuelType'], drop_first=True)
x_one_encoded = x_one_encoded.astype(int)

numerical_cols = ['year', 'mileage', 'tax', 'mpg', 'engineSize']
scaler = StandardScaler()
x_one_encoded[numerical_cols] = scaler.fit_transform(x_one_encoded[numerical_cols])
for col in x_one_encoded.select_dtypes(include='bool').columns:
    x_one_encoded[col] = x_one_encoded[col].astype(int)

x_train, x_test, y_train, y_test = train_test_split(x_one_encoded, y, test_size=0.33, random_state=42)
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
n = x_test.shape[0]
p = x_test.shape[1]
adj_r2 = 1 - ((1-r2)*(n-1))/(n-p-1)
print('ONE_HOT')
print('R2', round(r2, 4))
print('Adj R2', round(adj_r2, 4))

print('Training label-encoded model...')
xlabel = x.copy()
for col in ['model', 'transmission', 'fuelType']:
    encode = LabelEncoder()
    xlabel[col] = encode.fit_transform(xlabel[col].astype(str))

xlabel[['model', 'year', 'transmission', 'mileage', 'fuelType', 'tax', 'mpg', 'engineSize']] = scaler.fit_transform(
    xlabel[['model', 'year', 'transmission', 'mileage', 'fuelType', 'tax', 'mpg', 'engineSize']]
)

x_train2, x_test2, y_train2, y_test2 = train_test_split(xlabel, y, test_size=0.33, random_state=42)
model2 = LinearRegression()
model2.fit(x_train2, y_train2)
y_pred2 = model2.predict(x_test2)
r2_2 = r2_score(y_test2, y_pred2)
n2 = x_test2.shape[0]
p2 = x_test2.shape[1]
adj_r2_2 = 1 - ((1-r2_2)*(n2-1))/(n2-p2-1)
print('LABEL')
print('R2', round(r2_2, 4))
print('Adj R2', round(adj_r2_2, 4))
