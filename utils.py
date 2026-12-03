# Programmer: Hoby Miller
# Class: CSPC 222-01, Fall 2026
# Final Project
# 12/10
# 
# Description: Utils file for Final Nutrition and Grocery Costs Project

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

df = pd.read_csv("grocery_costs_and_macros_raw.csv", header=0, index_col=0)

def make_line_chart(df):
    x = df.index
    y_carbs = df["Total Day Carbs"]
    y_protein = df["Total Day Protein"]
    plt.figure(layout="constrained")
    plt.plot(x, y_carbs, label="Total Day Carbs", c="orange", lw=2)
    plt.plot(x, y_protein, label="Total Day Protein", c="green", lw=2)
    plt.title("Hoby Miller Fall Semester 2026 Carb and Protein Intake")
    plt.axhspan(140, 400, label="Protein Goal Range", color="lightgreen")
    plt.axhspan(200, 350, label="Carbs Goal Range", color="navajowhite") 
    plt.xlabel("Day #")
    plt.ylabel("Carbs and Protein")
    plt.legend(loc="lower right")
    plt.show

def make_bar_chart(df, col):
    grouped_by_week = df.groupby("Week")
    weeks = [1,2,3,4,5,6,7,8]
    curr_week_list = []
    for week in weeks:
        curr_week = grouped_by_week.get_group(week)
        curr_week_list.append(curr_week[col].mean())
    x = ["Week 1", "Week 2", "Week 3", "Week 4", "Week 5", "Week 6", "Week 7", "Week 8"]
    y = curr_week_list
    plt.figure(layout="constrained")
    plt.bar(x, y)
    plt.title(f'{col} per Week')
    plt.show

def hyp_test(ds1, ds2):
    t_obs, p_val = stats.ttest_ind(ds1, ds2)

    p_val = p_val
    print(f't_obs: {t_obs:.3f}')
    print(f'p_value: {p_val:.3f}')
    if p_val > 0.01:
        print("Do Not Reject")
    else:
        print("Reject null")