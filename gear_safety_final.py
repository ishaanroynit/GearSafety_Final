import pandas as pd
import openpyxl
import numpy as np
# Import data
data = pd.read_excel("train.xlsx")
data_test = pd.read_excel("test.xlsx")

# SAFETY INDEX
def safety_index(m, z, b, T_Nm, rpm, sut, temp):
    d = m * z                                   # Step 1: pitch diameter (mm)
    Wt = 2 * (T_Nm * 1000) / d                  # Step 2: tooth load (N), T converted N·m -> N·mm
    Y = 0.154 - 0.912 / z                       # Step 3: Lewis form factor
    sigma_b = Wt / (b * m * Y)                  # Step 4: bending stress (MPa)
    sigma_allow = sut / 2.5                     # Step 5: allowable stress (MPa)

    speed_factor = 1 + 0.00005 * (rpm - 500)
    temp_factor = 1 + 0.0015 * max(temp - 40, 0)
    sigma_eff = sigma_b * speed_factor * temp_factor

    return sigma_allow / sigma_eff              # Step 6: safety index


def classify(si):
    return "Safer (Class 0)" if si >= 1.0 else "High Risk (Class 1)"


# convert data using numpy

data_Array = (np.asarray(data , dtype=float))
# Test_array = np.log(np.asarray(data_test, dtype = float))
# print(data_Array)
# print(Test_array)


# split features and label
x = np.log(data_Array[:,:7])
# print(x)
y = data_Array[:,-1]
# print(y)

# split data
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y, test_size= 0.2,random_state= 42, stratify=y)

# print(x_train.shape,y_train.shape,x_test.shape,y_test.shape)

#Till here we have data splitted with the values in log.
# ==================================================================================================


#Libraries import
import sklearn
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix,ConfusionMatrixDisplay,accuracy_score,recall_score,precision_score,f1_score

# =============================================================================================
# Random forest model
model_RndForest = RandomForestClassifier(random_state=42)
model_RndForest.fit(x_train,y_train)
Rnd_forest_predict = model_RndForest.predict(x_test)


# Logistic Regression Model
model_logReg = LogisticRegression()
model_logReg.fit(x_train,y_train)
logReg_predict = model_logReg.predict(x_test)

# ===================================================================================================

# classfication report of randomforest
classification_re=classification_report(y_test,Rnd_forest_predict)
print("Classification report of RandomForest:\n", classification_re)
disp=ConfusionMatrixDisplay(confusion_matrix(y_test,Rnd_forest_predict))
print(disp.plot())
# CLASSIFICATION REPORT OF LOGISTIC REGRESSION :
classification_re_reg=classification_report(y_test,logReg_predict)
print("Classification report of LogisticRegression:\n", classification_re_reg)
disp_reg=ConfusionMatrixDisplay(confusion_matrix(y_test,logReg_predict))
print(disp_reg.plot())
plt.show()

# ===================================================================================================

# TRAIN AND VALIDATION OF MODEL 


from sklearn.model_selection import cross_val_score, StratifiedKFold

# 5 FOLD CROSS VALIDATION FOR LOGISTIC REGRESSION
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model_logReg, x_train, y_train, cv=cv, scoring="accuracy")

print("scores for LogisticRegression is : " , scores)
print("Mean score for LogisticRegression is : " , scores.mean())
print("Standard deviation of scores for LogisticRegression is : " , scores.std())

# 5 FOLD CROSS VALIDATION FOR LOGISTIC REGRESSION
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model_RndForest, x_train, y_train, cv=cv, scoring="accuracy")

print("scores for RandomForestClassifier is : " , scores)
print("Mean score for RandomForestClassifier is : " , scores.mean())
print("Standard deviation of scores for RandomForestClassifier is : " , scores.std())

# ====================================================================================================
# THRESHOLD
# probability of High Risk (class 1) for each test gear
proba = model_logReg.predict_proba(x_test)[:, 1]
test_array = np.asarray(data_test, dtype=float)
a = test_array[:, :7]
test_labels = test_array[:, -1].astype(int)
test_features_log = np.log(a)   
       
# 1. model probability (class 1 = High Risk)
proba_test = model_logReg.predict_proba(test_features_log)[:, 1]

# 2. class using formula of safety index  (m, z, b, T, RPM, Sut, Temp order mein)
SI = np.array([safety_index(*row) for row in a])
formula_class = (SI < 1).astype(int)

# 3. odd labels: label vs formula 
print("Odd labels (label != formula):", np.sum(test_labels != formula_class))

# 4. Threshold for different cases
summary = []
for t in [0.5, 0.4, 0.3, 0.2]:
    pred = (proba_test >= t).astype(int)
    disagree = np.where(pred != formula_class)[0]

    model_err, odd_lab = 0, 0
    print(f"\n===== Threshold {t} : {len(disagree)} disagreements =====")
    for i in disagree:
        if test_labels[i] == formula_class[i]:
            kind = "MODEL ERROR"
            model_err += 1
        else:
            kind = "ODD LABEL"
            odd_lab += 1
        

    missed = np.sum((formula_class == 1) & (pred == 0))   # risky ko safe bola
    false_alarm = np.sum((formula_class == 0) & (pred == 1))
    summary.append((t, len(disagree), model_err, odd_lab, missed, false_alarm))

print("\nThreshold  Disagree  ModelErr  OddLabel  Missed  FalseAlarm")
for row in summary:
    print(f"{row[0]:<10} {row[1]:<9} {row[2]:<9} {row[3]:<9} {row[4]:<7} {row[5]}")
         

# =========================================================================================
# Gear A 
si_a = safety_index(m=4.0, z=36, b=30, T_Nm=60, rpm=1200, sut=700, temp=50)
print(f"Gear A: Safety Index = {si_a:.2f} -> {classify(si_a)}")

# Gear B
si_b = safety_index(m=2.5, z=24, b=20, T_Nm=150, rpm=2000, sut=500, temp=90)
print(f"Gear B: Safety Index = {si_b:.3f} -> {classify(si_b)}")

# gear B prediction 
b_predict_logReg = model_logReg.predict(np.log(np.array([2.5,24,20,150,2000,500,90])).reshape(1,-1))
b_predict_RndForest = model_RndForest.predict(np.log(np.array([2.5,24,20,150,2000,500,90])).reshape(1,-1))

print("Prediction of LogisticRegression is :" , b_predict_logReg)

if b_predict_logReg == 1:
    print("Logistic Regression model predicts that Gear B is risky")
else:

    print("Logistic Regression model predicts that Gear B is safe")


print("Prediction of RandomForestClassifier is :" , b_predict_RndForest)
if b_predict_RndForest == 1:
    print("RandomForestClassifier model predicts that Gear B is risky")
else:

    print("RandomForestClassifier model predicts that Gear B is safe")

# ===========================================================================================================
# error in test data vs formula

test_array = np.asarray(data_test)
a = test_array[:,:7]
test_features_log = np.log(a)
test_labels = test_array[:,-1]
safety_index_array = np.empty(len(a))

# probability of class 1 (High Risk) -> [:, 1] zaroori hai
test_predict_log1 = model_logReg.predict_proba(test_features_log)[:, 1]
test_predict_log = (test_predict_log1 >= 0.4).astype(int)
test_predict_forest1 = model_RndForest.predict_proba(test_features_log)[:, 1]
test_predict_forest = (test_predict_forest1 >= 0.4).astype(int)

# Error for Logistic model and Threshold 0.4
for i in range(len(a)):

    safety_index_array[i] = safety_index(a[i][0], a[i][1], a[i][2], a[i][3], a[i][4], a[i][5], a[i][6])

    if safety_index_array[i] >= 1 and test_predict_log[i] == 1:
        print("===================================================================================")
        print("For the gear with these features\n", a[i,:], "\nSafety index is greater than 1 (safer) but model predicts the opposite")
        if test_labels[i] == 1:
            print("This gear has label error")
        else:
            print("Our model has wrong prediction")

    elif safety_index_array[i] < 1 and test_predict_log[i] == 0:
        print("===================================================================================")
        print("For the gear with these features\n", a[i,:], "\nSafety index is less than 1 (risky) but model predicts the opposite")
        if test_labels[i] == 0:
            print("This gear has label error")
        else:
            print("Our model has wrong prediction")

    elif safety_index_array[i] >= 1 and test_predict_log[i] == 0:
        if test_labels[i] == 1:
            print("===================================================================================")
            print("For the gear with these features\n", a[i,:], "\nSafety index is greater than 1 (safer) and model also says safer")
            print("But the label says High Risk -> This gear has label error")

    elif safety_index_array[i] < 1 and test_predict_log[i] == 1:
        if test_labels[i] == 0:
            print("===================================================================================")
            print("For the gear with these features\n", a[i,:], "\nSafety index is less than 1 (risky) and model also says risky")
            print("But the label says Safer -> This gear has label error")