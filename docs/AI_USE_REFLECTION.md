# AI Use Reflection

## How I Used AI

I used Claude as a coding and design partner for this project. Claude wrote the code for document extraction, chunking, indexing, retrieval, the answer module, the evaluation scripts and the Streamlit app. It also suggested the evaluation approach and helped me draft the README.

I ran every command on my own computer, tested each step and shared the actual outputs with Claude for review. All screenshots, test results and scores in this repository came from my own runs.

## Decisions I Made Myself

The main project decisions were mine. I chose the project, decided to use free tools and services, and selected Streamlit for the application.

I also made sure I understood the evaluation process before moving forward. I first used a separate calibration set to choose the retrieval cutoff, keeping it separate from the final evaluation questions.

During application testing, I tested the application using my own questions, checked the answers and evidence against the original PDFs, and noticed that the Ask button stayed disabled until I clicked outside the text box.

## Where AI Was Wrong

After test T14 failed, Claude explained it by saying the definition chunk probably matched the question less well because it covers several terms at once, and it stated this as if it were the cause. We never tested that idea. The retrieval output showed the correct chunk was found as the second result, with the best score just below the cutoff, which fits the explanation but does not prove it. I recorded the cause as untested in the README.

The PDF text also had unwanted spaces inside words, such as "P olicy manager", which showed up in the app. We fixed this in the display layer only.

## Responsible Use

I used only publicly available policy documents, and the application does not use learner data. I stored the API key in my local ".env" file during development and in Streamlit secrets after deployment.

## What I Learned

T14 taught me that finding the right passage is not enough. The app found the correct passage for that question, but its match score was just under the cutoff, so the app refused to answer a question it could have answered. This is why I tested with questions kept separate from the ones used to set the cutoff: it showed me a weakness that I would not have seen otherwise. The project also showed me why checking quotes and having the app refuse when it is not sure are important in a RAG application.