# Legacy StudyPal (Streamlit + LangChain prototype)

This folder holds the original single-user prototype, unchanged, for reference
while the new platform (`backend/`, later `frontend/`) reaches feature parity.
It will be removed once the new app covers everything here.

The legacy code resolves paths relative to this folder's parent of `src/`,
i.e. it expects `legacy/data/`. To run it, link the shared data folder first:

    cd legacy
    ln -s ../data data          # Windows: mklink /D data ..\data
    pip install -r requirements.txt
    cp src/env_template.txt .env      # then rename GROQ_API to GROQ_API_KEY
    cd src && python vectorize_script.py && streamlit run main.py
