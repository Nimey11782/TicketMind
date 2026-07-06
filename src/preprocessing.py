import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/raw/Sample_Customer_Support_Training.csv")

df = df[["instruction", "category", "intent", "response"]]
df = df.dropna()
df = df.drop_duplicates()

train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["intent"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df["intent"]
)

def format_example(row):
    prompt = f"""### Instruction:
You are a customer support assistant. Analyze the customer query, identify its category and intent, and generate an appropriate support response.

### Customer Query:
{row['instruction']}

### Response:
"""

    target = f"""Category: {row['category']}
Intent: {row['intent']}
Support Response: {row['response']}"""

    return prompt, target


#i am changing the df table colums earlier they were [instruction,category,intent,response ] 
#now i am going to pass each row of df into apply_formatting which will convert it into tuples (prompt,target) and them make new df->[prompt,target]
#prompt has ###instruction& query , instruction -> (new instruction given to llm) you are a customer service agent and query-> i want to refund my order 
#target has category,intent and response 

def apply_formatting(df):
    formatted = df.apply(format_example, axis=1)#axis=1 means apply to every row & this returns tuples
    df["prompt"] = formatted.apply(lambda x: x[0])#x[0]=prompt
    df["target"] = formatted.apply(lambda x: x[1])#x[1]=target
    return df[["prompt", "target"]]

train_df = apply_formatting(train_df)
val_df = apply_formatting(val_df)
test_df = apply_formatting(test_df)


train_df.to_json(
    "data/processed/train.jsonl",
    orient="records",
    lines=True
)

val_df.to_json(
    "data/processed/validation.jsonl",
    orient="records",
    lines=True
)

test_df.to_json(
    "data/processed/test.jsonl",
    orient="records",
    lines=True
)
