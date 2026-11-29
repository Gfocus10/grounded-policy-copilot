# AI Use Reflection

## How I Used AI

I used Claude as a coding and design partner for this project. Claude wrote the code for document extraction, chunking, indexing, retrieval, the answer module, the evaluation scripts and the Streamlit app. It also suggested the evaluation approach and helped me draft the README.

I ran every command on my own computer, tested each step and shared the actual outputs with Claude for review. All screenshots, test results and scores in this repository came from my own runs.

## Decisions I Made Myself

The main project decisions were mine. I chose the project, decided to use free tools and services, and selected Streamlit for the application.

I also made sure I understood the evaluation process before moving forward. I first used a separate calibration set to choose the retrieval cutoff, keeping it separate from the final evaluation questions.

During application testing, I tested the application using my own questions, checked the answers and evidence against the original PDFs, and noticed that the Ask button stayed disabled until I clicked outside the text box.

## Where AI Was Wrong

After test T14 failed, Claude first explained that the definition chunk was being "diluted" across several topics. When we looked at the retrieval output together, the correct chunk was actually the second result, and the best score was just below the cutoff. Since the explanation was not supported by the results, I recorded the cause as untested in the README.

The PDF text also had unwanted spaces inside words, such as "P olicy manager", which showed up in the app. Claude fixed this in the display layer only.

## Responsible Use

I used only publicly available policy documents, and the application does not use learner data. I stored the API key in my local ".env" file during development and in Streamlit secrets after deployment.

## What I Learned

T14 taught me that retrieving the right passage is not enough, because a refusal threshold can still wrongly block a good question. This is why testing with questions kept separate from the ones used to set the threshold matters. It also showed me why checking quotations and using refusal rules are important in a RAG application.