import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()

class Analysis:
    def __init__(self):

        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
        )

        # self.llm = OpenAI(
        #     api_key=os.getenv('GROQ_API_KEY'),
        #     base_url="https://api.groq.com/openai/v1",
        # )
        self.message = [
            {
                'role': 'system',
                'content': "Classify the sentiment of the text as posithive, negative, neutral"
            }
        ]

    def sentimental_analysis(self, text):

        labels = ['positive', 'negative', 'neutral']
        result = self.classifier(text, candidate_labels=labels)
        return result 

        # responce = self.llm.chat.completions.create(
        #     model="openai/gpt-oss-120b",
        #     temperature=0.1,
        #     messages=[
        #         *self.message,
        #         {'role':'user','content':text}
        #     ],
        # )
        # return responce.choices[0].message.content
         

def main():
    analysis = Analysis()
    sentimental_result = analysis.sentimental_analysis('I like the movei')
    print(sentimental_result)

if __name__ == "__main__":
    main()