import numpy as np
import pandas as pd


class FeatureEngineer:
    def __init__(self):
        self.tenure_threshold = None
        self.spending_threshold = None

    def fit(self, df):
        self.tenure_threshold = df['tenure_years'].median()

        total_spending = df[
            ['MntWines','MntFruits','MntMeatProducts',
             'MntFishProducts','MntSweetProducts','MntGoldProds']
        ].sum(axis=1)

        self.spending_threshold = total_spending.median()

    def transform(self, df):
        df = df.copy()

        spending_cols = df[['MntWines','MntFruits','MntMeatProducts',
                            'MntFishProducts','MntSweetProducts','MntGoldProds']]
        df['total_spending'] = spending_cols.sum(axis=1)

        df['total_purchases'] = df[['NumStorePurchases','NumWebPurchases']].sum(axis=1)

        df['is_web_dominant'] = (
            (df['total_purchases'] > 0) &
            (df['NumWebPurchases'] / df['total_purchases'].replace(0, np.nan) > 0.5)
        ).astype(int)

        deal_ratio = df['NumDealsPurchases'] / df['total_purchases'].replace(0, np.nan)
        df['value_optimizer'] = (
            (df['total_spending'] > self.spending_threshold) &
            (deal_ratio > 0.6)
        ).astype(int)

        df['spending_to_income_ratio'] = df['total_spending'] / df['Income'].replace(0, np.nan)

        total_dependents = df['Kidhome'] + df['Teenhome']
        df['family_load'] = pd.cut(
            total_dependents,
            bins=[-1, 0, 2, np.inf],
            labels=[0, 1, 2]
        ).astype(int)

        df['is_long_tenure'] = (
            df['tenure_years'] > self.tenure_threshold
        ).astype(int)

        return df