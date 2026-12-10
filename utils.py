# Programmer: Hoby Miller
# Class: CSPC 222-01, Fall 2026 
# Final Project
# 12/10
# 
# Description: Utils File for Final Nutrition and Grocery Cost Project

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

# df = pd.read_csv("grocery_costs_and_macros_raw.csv", header=0, index_col=0)

def make_line_chart_c_p(df):
    x = df.index
    y_carbs = df["Carbs (g)"]
    y_protein = df["Protein (g)"]
    plt.figure(layout="constrained")
    plt.plot(x, y_carbs, label="Total Day Carbs", c="orange", lw=2)
    plt.plot(x, y_protein, label="Total Day Protein", c="green", lw=2)
    # Way to make the y axis go down to 0
    plt.plot([0,60], [0,0], c="white", lw=0)
    plt.title("Hoby Miller Fall Semester 2026 Carb and Protein Consumption")
    plt.axhspan(200, 350, label="Carbs Goal Range", color="navajowhite") 
    plt.plot([-3,63], [150,150], label="Protein Goal Minimum", c="darkgreen", lw=1, ls="--")
    plt.xlabel("Day #")
    plt.ylabel("Grams of Protein or Carbs")
    plt.legend(loc="upper right", fontsize="small")
    plt.show

def make_line_chart_cals(df):
    x = df.index
    y_cals = df["Calories"]
    plt.figure(layout="constrained")
    plt.plot(x, y_cals, label="Total Day Calories", c="black", lw=2)
    # Way to make the y axis go down to 0
    plt.plot([0,60], [0,0], c="white", lw=0)
    plt.title("Hoby Miller Fall Semester 2026 Daily Calorie Consumption")
    plt.axhspan(2000, 3000, label="Cals Goal Range", color="lemonchiffon") 
    plt.xlabel("Day #")
    plt.ylabel("Calories")
    plt.legend(loc="upper right", fontsize="small")
    plt.show

def make_bar_chart(grouped_by_week, col):
    weeks = [1,2,3,4,5,6,7,8,9,10,11]
    curr_week_list = []
    for week in weeks:
        curr_week = grouped_by_week.get_group(week)
        curr_week_list.append(curr_week[col].mean())
    x = ["Wk 1", "Wk 2", "Wk 3", "Wk 4", "Wk 5", "Wk 6", "Wk 7", "Wk 8", "Wk 9", "Wk 10", "Wk 11"]
    y = curr_week_list
    plt.figure(layout="constrained")
    plt.bar(x, y)
    plt.ylabel(f'Avg. {col}')
    if col == "Total Day Cost ($)" or "Functional Day Cost ($)":
        plt.title(f'Average {col} per Week')
    else:
        plt.title(f'Average Daily {col} per Week')
    plt.show

def hyp_test_2samp(ds1, ds2):
    t_obs, p_val = stats.ttest_ind(ds1, ds2)

    p_val = p_val
    print(f't_obs: {t_obs:.3f}')
    print(f'p_value: {p_val:.3f}')
    if p_val > 0.01:
        print("Do Not Reject")
    else:
        print("Reject null")

def hyp_test_1samp(ds1, x):
    t_obs, p_val = stats.ttest_1samp(ds1, x)
    print(f't_obs: {t_obs}')
    print(f'p_value: {p_val}')

    alpha = 0.01
    if p_val > alpha:
        print("Do Not Reject")
    else:
        print("Reject null")

def make_protein_classes(merged_df, fail_protein):
    classified_df = merged_df.copy()
    to_replace_fail = []
    for fail in fail_protein.index:
        to_replace_fail.append(fail)
    for fail in to_replace_fail:
        classified_df["Protein (g)"] = classified_df["Protein (g)"].replace([classified_df.iloc[fail-1, 4]], "Fail")
    to_replace_success = []
    for i in range(1,61):
        if i not in to_replace_fail:
            to_replace_success.append(i)
    for success in to_replace_success:
        classified_df["Protein (g)"] = classified_df["Protein (g)"].replace([classified_df.iloc[success-1, 4]], "Goal Met")
    return classified_df["Protein (g)"]

def setup_train_test_split(X, y):
    
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
    return X_train, X_test, y_train, y_test

def make_tree(X, X_train, X_test, y_train, y_test):
    from sklearn.tree import DecisionTreeClassifier, plot_tree
    import matplotlib.pyplot as plt

    tree_clf = DecisionTreeClassifier(criterion="entropy")
    tree_clf.fit(X_train, y_train)
    y_pred_tree = tree_clf.predict(X_test)

    plt.figure(layout="constrained", dpi=300)
    plot_tree(tree_clf, feature_names=X.columns, filled=True)
    plt.show
    
    from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

    tree_acc = accuracy_score(y_test, y_pred_tree)
    cm_tree = confusion_matrix(y_test, y_pred_tree)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_tree, display_labels=tree_clf.classes_)
    print(f'Decision Tree Accuracy: {tree_acc:.2f}')
    disp.plot()


def setup_scaler(X_train, X_test):
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    scaler.fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled

def make_knn(X_train, X_test, y_train, y_test, k):
    from sklearn.neighbors import KNeighborsClassifier

    knn_clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn_clf.fit(X_train, y_train)
    y_predicted = knn_clf.predict(X_test)

    from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

    acc_knn = accuracy_score(y_test, y_predicted)
    print(f'KNN {k} Accuracy: {acc_knn:.2f}')

    cm_knn = confusion_matrix(y_test, y_predicted)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_knn, display_labels=knn_clf.classes_)
    disp.plot()

'''def setup_regression_split(df, attr):
    x = df[attr]
    y = df["Protein (g)"]
    return x, y'''

def run_regression(x, y, attr):
    from sklearn.linear_model import LinearRegression
    lin_reg = LinearRegression()
    lin_reg.fit(x, y)

    m = lin_reg.coef_[0]
    b = lin_reg.intercept_
    print(f'm: {m:.2f}, b: {b:.2f}')
    y_pred = lin_reg.predict(x)

    from sklearn.metrics import r2_score
    r2 = r2_score(y,y_pred)
    print(f'R2: {r2:.3f}')

    x_ = x.iloc[:,0]
    plt.scatter(x_, y)
    plt.xlabel(attr)
    plt.ylabel("Protein (g)")
    plt.plot([x_.min(), x_.max()], [m*x_.min()+b, m*x_.max()+b], lw=4, c="red")
    plt.show()
