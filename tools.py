from langchain.tools import Tool
import pandas as pd
import numpy as np
from causalml.inference.meta import BaseSClassifier
from xgboost import XGBClassifier

# Function for custom tool
def uplift_func(file_path: str):
    """
    Load a CSV or Excel file into a dataframe, 
    then create and predict an uplift model with CausalML.
    """
    # Load dataframe
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    elif file_path.endswith(".xlsx") or file_path.endswith(".xls"):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("File must be .csv or .xlsx")
    
    # Outcome variable
    y = df['conversion'].values  # Replace 'conversion' with your actual outcome column name

    # Create treatment column
    treatment = np.select(
        [
            df['discount_cat_Low'] == 1,
            df['discount_cat_Medium'] == 1,
            df['discount_cat_High'] == 1
        ],
        ['Low', 'Medium', 'High'],
        default='control'
    )

    # Covariates: drop treatment indicator columns + outcome
    treatment_cols = ['discount_cat_Low', 'discount_cat_Medium', 'discount_cat_High']
    X = df.drop(columns=treatment_cols + ['conversion', 'email', 'name'])

    # Use XGBClassifier with BaseSClassifier
    s_learner = BaseSClassifier(XGBClassifier(random_state=42), control_name='control')

    # Predict treatment effect for each record and each discount level
    s_learner_ite = s_learner.fit_predict(X, treatment, y)

    # Converting to Dataframe
    s_learner_ite_df = pd.DataFrame(s_learner_ite, columns=['Low', 'Medium', 'High'])
    s_learner_ite_df = s_learner_ite_df.join(df['email'])
    
    # Convert S-learner ITE predictions to DataFrame
    s_learner_ite_df = pd.DataFrame(s_learner_ite, columns=['Low', 'Medium', 'High'])
    cols = ['Low','Medium','High']

    # Compute 50th percentile for each column
    p50 = s_learner_ite_df[cols].quantile(0.5).values

    # Convert to NumPy array
    vals = s_learner_ite_df[cols].values

    # Identify rows where all values <= 0
    do_not_disturb = (vals <= 0).all(axis=1)

    # Identify values above 50th percentile
    above_p50 = vals > p50  # shape (n_rows, 3)

    # For rows where any value is above 50th percentile, select the column with the max value
    max_col_idx = np.where(above_p50.any(axis=1),
                        np.where(above_p50, vals, -np.inf).argmax(axis=1),
                        -1)  # -1 for rows with no value above p50

    # Map indices to column names, default to "N/A"
    discount_action = np.full(vals.shape[0], "N/A", dtype=object)
    discount_action[max_col_idx != -1] = np.array(cols)[max_col_idx[max_col_idx != -1]]

    # Assign "Do Not Disturb" where applicable
    discount_action[do_not_disturb] = "Do Not Disturb"

    # Add column to dataframe
    s_learner_ite_df['Discount Action'] = discount_action

    # Join with emails and names
    s_learner_ite_df = s_learner_ite_df.join(df[['email', 'name']])

    # Print out estimated ATE, upper bound, and lower bound
    ate, lb, ub = s_learner.estimate_ate(X = X, treatment = treatment, y = y, return_ci = True)
    print('Average Treatment Effect for Low Discount: {:.2f} ({:.2f}, {:.2f}))'.format(ate[0], lb[0], ub[0]))
    print('Average Treatment Effect for Medium Discount: {:.2f} ({:.2f}, {:.2f}))'.format(ate[1], lb[1], ub[1]))
    print('Average Treatment Effect for High Discount: {:.2f} ({:.2f}, {:.2f}))'.format(ate[2], lb[2], ub[2]))

    return s_learner_ite_df

uplift_tool = Tool(
    name = "uplift_model",
    func = uplift_func,
    description = "Model the ITE of each discount level and use to categorize which discount (if any) to give to customers"
)

