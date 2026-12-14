# Task 3: Linear Regression (AI & ML Internship)

Simple and multiple linear regression on the **House Price Prediction** dataset (`Housing.csv`, from Kaggle: harishkumardatalab/housing-price-prediction) using Pandas, Scikit-learn and Matplotlib.

## What I did
1. Loaded the dataset and checked shape, missing values and duplicates.
2. Preprocessed: converted yes/no columns to 1/0 and one-hot encoded `furnishingstatus`.
3. Split the data into 80% train and 20% test (`random_state=42`).
4. Fitted a **simple** model (`price ~ area`) and a **multiple** model (`price ~ all features`) with `sklearn.linear_model.LinearRegression`.
5. Evaluated both with MAE, MSE, RMSE and R².
6. Plotted the regression line, actual vs predicted, residuals, coefficients and a correlation matrix.

## Project structure
```
task3-linear-regression/
├── data/Housing.csv
├── images/                 (created when you run the script)
├── linear_regression.py
├── coefficients.csv        (created when you run the script)
├── requirements.txt
└── README.md
```

## How to run
```
pip install -r requirements.txt   # includes kagglehub (dataset downloads automatically)
python linear_regression.py
```

## Results
| Model | MAE | MSE | R² |
|---|---|---|---|
| Simple (area) | 1,474,748 | 3,675,286,604,768 | 0.2729 |
| Multiple (all features) | 970,043 | 1,754,318,687,331 | 0.6529 |

## Interpretation
- **Simple model:** Area alone explains only about 27% of the variance in price. The coefficient (about 426) means each extra square foot adds roughly 426 to the price.
- **Multiple model:** Using all features raises R² to 0.65 and cuts MAE by about 34%, so the extra features clearly help.
- **Key coefficients:** Bathrooms (+10.9 lakh), air conditioning (+7.9 lakh), hot water heating (+6.8 lakh) and preferred area (+6.3 lakh) have the largest positive effects. Unfurnished houses are about 4.1 lakh cheaper than furnished ones.
- **Area coefficient drops to about 236** in the multiple model because other correlated features (bedrooms, bathrooms, stories) now share the effect.
- **Limitations:** R² of 0.65 means about 35% of the variation is unexplained. A linear model is a simple baseline, and the residual plot in `images/` shows whether the assumptions hold.

## Interview Questions and Answers

**1. What assumptions does linear regression make?**
Linearity (the relationship between X and y is a straight line), independence of errors, constant variance of errors (homoscedasticity), normally distributed errors, and no multicollinearity between features.

**2. How do you interpret the coefficients?**
A coefficient is the average change in the target for a one-unit increase in that feature, with all other features held constant. The intercept is the predicted value when all features are 0. A negative sign means the target goes down as the feature goes up.

**3. What is the R² score and its significance?**
R² is the fraction of the variance in the target that the model explains. It ranges up to 1. For example, 0.80 means the model explains 80% of the variation. Higher is better, but R² never decreases when you add features, so adjusted R² is better for multiple regression.

**4. When would you prefer MSE over MAE?**
When large errors are much worse than small ones, because MSE squares the errors and punishes big mistakes heavily. MSE is also smooth and differentiable, which makes it good for optimization. MAE is better when the data has outliers you don't want to dominate.

**5. How do you detect multicollinearity?**
Check the correlation matrix for highly correlated features, or calculate the Variance Inflation Factor (VIF). A VIF above 5 to 10 is a warning sign.

**6. What is the difference between simple and multiple regression?**
Simple regression uses one input feature (`y = b0 + b1x`). Multiple regression uses two or more (`y = b0 + b1x1 + b2x2 + ...`).

**7. Can linear regression be used for classification?**
Technically it can be forced to, by thresholding the output, but it is a poor choice because predictions can go below 0 or above 1 and it is sensitive to outliers. Logistic regression is the right tool.

**8. What happens if you violate regression assumptions?**
Coefficient estimates can become biased or unstable, standard errors and p-values become unreliable, and predictions get worse. Fixes include transforming variables (such as log), removing correlated features, adding polynomial terms, or using regularization (Ridge/Lasso).
