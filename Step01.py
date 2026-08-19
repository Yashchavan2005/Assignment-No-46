import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


Border = "-" * 40


# -----------------------------------------------------------------------------
# Function Name : LoadDataset
# Description   : Load the dataset from CSV file
# Input         : Datapath - Path of CSV file
# Output        : DataFrame
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def LoadDataset(Datapath):

    # Step 01 : Load Dataset

    print(Border)
    print("# Step 01 : Load Dataset")
    print(Border)

    df = pd.read_csv(Datapath)

    print("First 5 Records:")
    print(df.head())

    print("\nLast 5 Records:")
    print(df.tail())

    return df


# -----------------------------------------------------------------------------
# Function Name : UnwantedColumn
# Description   : Remove unwanted columns and check missing values
# Input         : df - Input DataFrame
# Output        : Cleaned DataFrame
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def UnwantedColumn(df):

    # Step 02 : Remove Unwanted Column

    print(Border)
    print("# Step 02 : Remove Unwanted Column")
    print(Border)

    if "Unnamed: 0" in df.columns:

        df = df.drop(columns=["Unnamed: 0"])

        print("Unwanted Column Removed Successfully")

    else:

        print("No Unwanted Column Found")

    print(df.head())
    print(df.tail())


    # Step 03 : Check Null Values

    print(Border)
    print("# Step 03 : Check Null Values")
    print(Border)

    print("Total Missing Values:")
    print(df.isnull().sum())

    return df


# -----------------------------------------------------------------------------
# Function Name : StatisticalSummary
# Description   : Display statistical summary of the dataset
# Input         : df - Input DataFrame
# Output        : DataFrame
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def StatisticalSummary(df):

    # Step 04 : Statistical Summary

    print(Border)
    print("# Step 04 : Statistical Summary")
    print(Border)

    print(df.describe())

    return df


# -----------------------------------------------------------------------------
# Function Name : Correlation
# Description   : Calculate correlation between numerical variables
# Input         : df - Input DataFrame
# Output        : DataFrame
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def Correlation(df):

    # Step 05 : Correlation

    print(Border)
    print("# Step 05 : Correlation")
    print(Border)

    print(df.corr())

    return df


# -----------------------------------------------------------------------------
# Function Name : IndependentDependent
# Description   : Separate independent and dependent variables
# Input         : df - Input DataFrame
# Output        : X - Independent variables
#                 Y - Dependent variable
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def IndependentDependent(df):

    # Step 06 : Separate Independent and Dependent Variables

    print(Border)
    print("# Step 06 : Separate Independent and Dependent Variables")
    print(Border)

    # Independent Variables
    # X is a 2D DataFrame

    X = df[["TV", "radio", "newspaper"]]

    # Dependent Variable
    # Y is a 1D Series

    Y = df["sales"]

    print("Independent Variables:")
    print(X.head())

    print("\nDependent Variable:")
    print(Y.head())

    return X, Y


# -----------------------------------------------------------------------------
# Function Name : SplitData
# Description   : Split dataset into training and testing datasets
# Input         : X - Independent variables
#                 Y - Dependent variable
# Output        : X_train, X_test, Y_train, Y_test
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def SplitData(X, Y):

    # Step 07 : Split Dataset

    print(Border)
    print("# Step 07 : Split Dataset")
    print(Border)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=42
    )

    print("X_train:", X_train.shape)
    print("X_test :", X_test.shape)

    print("Y_train:", Y_train.shape)
    print("Y_test :", Y_test.shape)

    return X_train, X_test, Y_train, Y_test


# -----------------------------------------------------------------------------
# Function Name : CreateModel
# Description   : Create a Linear Regression model
# Input         : None
# Output        : Linear Regression model
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def CreateModel():

    # Step 08 : Create Model

    print(Border)
    print("# Step 08 : Create Model")
    print(Border)

    model = LinearRegression()

    print("Model Created Successfully")

    return model


# -----------------------------------------------------------------------------
# Function Name : Train
# Description   : Train the Linear Regression model
# Input         : X_train - Training independent variables
#                 Y_train - Training dependent variable
#                 model   - Linear Regression model
# Output        : Trained model
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def Train(X_train, Y_train, model):

    # Step 09 : Train Model

    print(Border)
    print("# Step 09 : Train Model")
    print(Border)

    model = model.fit(X_train, Y_train)

    print("Model Trained Successfully")

    return model


# -----------------------------------------------------------------------------
# Function Name : Test
# Description   : Generate predictions using the trained model
# Input         : X_test - Testing independent variables
#                 model  - Trained model
#                 Y_test - Actual testing values
# Output        : Y_pred - Predicted values
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def Test(X_test, model, Y_test):

    # Step 10 : Test The Model

    print(Border)
    print("# Step 10 : Test The Model")
    print(Border)

    Y_pred = model.predict(X_test)

    print("Expected Answer:")
    print(Y_test[:3])

    print("\nPredicted Answer:")
    print(Y_pred[:3])

    return Y_pred


# -----------------------------------------------------------------------------
# Function Name : EvaluateModel
# Description   : Evaluate model using MSE, RMSE and R2 score
# Input         : Y_test - Actual values
#                 Y_pred - Predicted values
# Output        : MSE, RMSE and R2
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def EvaluateModel(Y_test, Y_pred):

    # Step 11 : Evaluate The Model

    print(Border)
    print("# Step 11 : Evaluate The Model")
    print(Border)

    # Mean Squared Error

    MSE = mean_squared_error(Y_test, Y_pred)

    # Root Mean Squared Error

    RMSE = np.sqrt(MSE)

    # R2 Score

    R2 = r2_score(Y_test, Y_pred)

    print("MSE  :", MSE)
    print("RMSE :", RMSE)
    print("R2   :", R2)

    return MSE, RMSE, R2


# -----------------------------------------------------------------------------
# Function Name : DisplayCoefficient
# Description   : Display model coefficients and intercept
# Input         : model - Trained Linear Regression model
# Output        : Coefficients and intercept
# Author        : Yash Chavan
# Date          : 19/08/2026
# -----------------------------------------------------------------------------

def DisplayCoefficient(model):

    # Step 12 : Display Coefficients

    print(Border)
    print("# Step 12 : Display Coefficients")
    print(Border)

    print("TV Coefficient        :", model.coef_[0])

    print("Radio Coefficient     :", model.coef_[1])

    print("Newspaper Coefficient :", model.coef_[2])

    print("Intercept             :", model.intercept_)


# -----------------------------------------------------------------------------
# Main Function
# -----------------------------------------------------------------------------

def main():

    # Step 01 : Load Dataset

    df = LoadDataset("Advertising.csv")

    # Step 02 & Step 03 : Data Cleaning

    df = UnwantedColumn(df)

    # Step 04 : Statistical Summary

    df = StatisticalSummary(df)

    # Step 05 : Correlation

    df = Correlation(df)

    # Step 06 : Separate Independent and Dependent Variables

    X, Y = IndependentDependent(df)

    # Step 07 : Split Dataset

    X_train, X_test, Y_train, Y_test = SplitData(X, Y)

    # Step 08 : Create Model

    model = CreateModel()

    # Step 09 : Train Model

    model = Train(X_train, Y_train, model)

    # Step 10 : Test Model

    Y_pred = Test(X_test, model, Y_test)

    # Step 11 : Evaluate Model

    MSE, RMSE, R2 = EvaluateModel(Y_test, Y_pred)

    # Step 12 : Display Coefficients

    DisplayCoefficient(model)


# -----------------------------------------------------------------------------
# Program Execution
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    main()
