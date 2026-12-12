# Transcribed from svm_credit_card_fraud_detection.pdf (cells [1]-[18]; cells [8], [11], [17] are not shown in the PDF).
# Only adaptation: read_csv path changed from "/home/umair-nawaz/Downloads/creditcard.csv"
# to "data/creditcard.csv". No other code was added or changed.

# %% [1]
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# %% [2]
import pandas as pd
df = pd.read_csv("data/creditcard.csv")
df

# %% [3]
df["Class"].value_counts()

# %% [4]
df.isnull().sum()

# %% [5]
y = df["Class"]
x = df.drop("Class",axis=1)

# %% [6]
y

# %% [7]
x

# %% [9]
scaler = StandardScaler()
scaled_data = scaler.fit_transform(x)
x = pd.DataFrame(scaled_data,columns=x.columns)
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

smote = SMOTE(random_state=42)
x_train_res,y_train_res = smote.fit_resample(x_train,y_train)
model = svm.LinearSVC()
model.fit(x_train_res,y_train_res)

# %% [10]
y_pred = model.predict(x_test)

# %% [12]
from sklearn.metrics import accuracy_score,recall_score,precision_score,confusion_matrix,classification_report

# %% [13]
recall_score(y_test,y_pred)

# %% [14]
precision_score(y_test,y_pred)

# %% [15]
accuracy_score(y_test,y_pred)

# %% [16]
confusion_matrix(y_test,y_pred)

# %% [18]
y_test.value_counts()
