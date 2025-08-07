import re
import pandas as pd
import numpy as np
import emoji
from collections import Counter
import matplotlib.pyplot as plt
from PIL import Image
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator

# Extract Time
def date_time(s):
    pattern = r'^([0-9]{1,2})(\/)([0-9]{1,2})(\/)([0-9]{2,4}), ([0-9]{1,2}):([0-9]{2})[ ]?(AM|PM|am|pm)? -'
    result = re.match(pattern, s)
    return bool(result)

# Find Authors or Contacts
def find_author(s):
    s = s.split(":")
    return len(s) == 2

# Finding Messages
def getDatapoint(line):
    try:
        splitline = line.split(' - ')
        dateTime = splitline[0]
        date, time = dateTime.split(", ")
        message = " ".join(splitline[1:])
        if find_author(message):
            splitmessage = message.split(": ")
            author = splitmessage[0]
            message = " ".join(splitmessage[1:])
        else:
            author = None
        return date, time, author, message
    except Exception as e:
        return None, None, None, None


data = []
conversation = 'anurag.txt'
with open(conversation, encoding="utf-8") as fp:
    fp.readline()
    messageBuffer = []
    date, time, author = None, None, None
    while True:
        line = fp.readline()
        if not line:
            break
        line = line.strip()
        if date_time(line):
            if len(messageBuffer) > 0:
                data.append([date, time, author, ' '.join(messageBuffer)])
            messageBuffer.clear()
            date, time, author, message = getDatapoint(line)
            messageBuffer.append(message)
        else:
            messageBuffer.append(line)
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Download VADER lexicon if not already downloaded
nltk.download('vader_lexicon')

# Create DataFrame
df = pd.DataFrame(data, columns=["Date", "Time", "Author", "Message"])
df['Date'] = pd.to_datetime(df['Date'])

# Drop rows with missing authors/messages
data = df.dropna(subset=["Author", "Message"])

# Initialize Sentiment Analyzer
sentiments = SentimentIntensityAnalyzer()

# Apply sentiment analysis
data["Positive"] = data["Message"].apply(lambda x: sentiments.polarity_scores(x)["pos"])
data["Negative"] = data["Message"].apply(lambda x: sentiments.polarity_scores(x)["neg"])
data["Neutral"]  = data["Message"].apply(lambda x: sentiments.polarity_scores(x)["neu"])

# Show first few rows
print(data.head())

x = sum(data["Positive"])
y = sum(data["Negative"])
z = sum(data["Neutral"])

def sentiment_score(a, b, c):
    if (a>b) and (a>c):
        print("Positive 😊 ")
    elif (b>a) and (b>c):
        print("Negative 😠 ")
    else:
        print("Neutral 🙂 ")
sentiment_score(x, y, z)
