import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from langchain_ollama import OllamaLLM

# Load data
df = pd.read_excel("Retail-Supply-Chain-Sales-Dataset.xlsx")
df["Order Date"] = pd.to_datetime(df["Order Date"])

# LLM
llm = OllamaLLM(model="llama3")

st.title("AI Business Analytics Assistant")

question = st.text_input("Ask about your data")

def autonomous_analysis():

    stats = f"""
    Total Sales: {df['Sales'].sum():,.2f}
    Average Profit: {df['Profit'].mean():,.2f}
    Total Orders: {len(df)}
    Regions: {df['Region'].unique()}
    Categories: {df['Category'].unique()}
    """

    prompt = f"""
    You are a senior business analyst.

    Analyze the dataset:

    {stats}

    Provide insights, risks, and recommendations.
    """

    return llm.invoke(prompt)

if question:

    if "trend" in question.lower():

        monthly = df.groupby(df["Order Date"].dt.to_period("M"))["Sales"].sum()
        monthly.index = monthly.index.to_timestamp()

        st.line_chart(monthly)

        st.write("Monthly sales trend shown.")

    elif "region" in question.lower():

        region_sales = df.groupby("Region")["Sales"].sum()
        st.bar_chart(region_sales)

        st.write(region_sales)

    elif "total" in question.lower():

        st.write(f"Total Sales: {df['Sales'].sum():,.2f}")

    elif "report" in question.lower() or "analyze" in question.lower():

        st.write(autonomous_analysis())

    else:

        st.write(llm.invoke(question))
