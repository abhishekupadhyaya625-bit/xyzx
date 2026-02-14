import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Healthcare Cost & Department Efficiency Analytics", layout="wide")

st.title("🏥 Healthcare Cost & Department Efficiency Analytics Dashboard")

# -----------------------------
# 1️⃣ Generate Synthetic Dataset
# -----------------------------

@st.cache_data
def generate_data(n=1000):
    np.random.seed(42)

    departments = ["Surgery", "General Medicine", "Orthopedics", "Cardiology", "Neurology"]
    department = np.random.choice(departments, n)

    stay_duration = np.random.randint(1, 15, n)

    base_cost = {
        "Surgery": 50000,
        "General Medicine": 15000,
        "Orthopedics": 30000,
        "Cardiology": 40000,
        "Neurology": 35000
    }

    treatment_cost = [
        base_cost[d] + np.random.normal(5000, 8000) + stay_duration[i]*2000
        for i, d in enumerate(department)
    ]

    insurance_recovery = [cost * np.random.uniform(0.5, 0.9) for cost in treatment_cost]

    df = pd.DataFrame({
        "Department": department,
        "Stay_Duration_Days": stay_duration,
        "Treatment_Cost": treatment_cost,
        "Insurance_Recovery": insurance_recovery
    })

    return df

df = generate_data()

# -----------------------------
# 2️⃣ Upload Dataset Option
# -----------------------------
uploaded_file = st.file_uploader("Upload your dataset (optional)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

st.subheader("📊 Raw Dataset Preview")
st.dataframe(df.head())

# -----------------------------
# 3️⃣ Data Cleaning
# -----------------------------
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

# -----------------------------
# 4️⃣ Feature Engineering
# -----------------------------
df["Cost_per_Day"] = df["Treatment_Cost"] / df["Stay_Duration_Days"]
df["Recovery_Rate"] = df["Insurance_Recovery"] / df["Treatment_Cost"]

# -----------------------------
# 5️⃣ Normalization
# -----------------------------
scaler = StandardScaler()
df[["Treatment_Cost_Norm"]] = scaler.fit_transform(df[["Treatment_Cost"]])

st.subheader("🧹 Cleaned & Engineered Dataset")
st.dataframe(df.head())

# -----------------------------
# 6️⃣ Business Question 1
# -----------------------------
st.header("📌 Business Insights")

st.subheader("1️⃣ Which departments generate the highest treatment costs?")
dept_cost = df.groupby("Department")["Treatment_Cost"].mean().sort_values(ascending=False)
st.write(dept_cost)

plt.figure()
dept_cost.plot(kind="bar")
plt.title("Average Treatment Cost by Department")
st.pyplot(plt)

# -----------------------------
# 7️⃣ Business Question 2
# -----------------------------
st.subheader("2️⃣ Are surgery cases significantly more expensive than general medicine cases?")

surgery = df[df["Department"] == "Surgery"]["Treatment_Cost"]
general = df[df["Department"] == "General Medicine"]["Treatment_Cost"]

t_stat, p_value = stats.ttest_ind(surgery, general)

st.write("T-statistic:", t_stat)
st.write("P-value:", p_value)

if p_value < 0.05:
    st.success("Surgery cases are significantly more expensive than General Medicine (Reject H0)")
else:
    st.warning("No significant difference found")

# -----------------------------
# 8️⃣ Business Question 3
# -----------------------------
st.subheader("3️⃣ How does length of stay affect treatment cost?")

corr = df["Stay_Duration_Days"].corr(df["Treatment_Cost"])
st.write("Correlation:", corr)

plt.figure()
sns.scatterplot(data=df, x="Stay_Duration_Days", y="Treatment_Cost")
plt.title("Stay Duration vs Treatment Cost")
st.pyplot(plt)

# -----------------------------
# 9️⃣ Business Question 4
# -----------------------------
st.subheader("4️⃣ Are insurance recoveries consistent across departments?")

recovery = df.groupby("Department")["Recovery_Rate"].mean()
st.write(recovery)

plt.figure()
recovery.plot(kind="bar")
plt.title("Average Insurance Recovery Rate by Department")
st.pyplot(plt)

# -----------------------------
# 🔟 Business Question 5
# -----------------------------
st.subheader("5️⃣ Which departments require cost-control strategies?")

loss = df.groupby("Department").apply(
    lambda x: (x["Treatment_Cost"] - x["Insurance_Recovery"]).mean()
).sort_values(ascending=False)

st.write("Average Net Cost Burden per Department:")
st.write(loss)

st.success("Departments with highest net burden need cost-control focus.")

st.markdown("----")
st.write("✅ End-to-End Analytics Complete")