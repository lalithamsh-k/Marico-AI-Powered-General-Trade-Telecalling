# place index.html in a folder named static before working
1. run python3 llm.py and test_tools.py for required packages
2. for main.py: Run from the folder that contains data/ and static/:
    uvicorn main:app --port 8000
Then open http://localhost:8000
3. run the ipynb file in the same folder as Marico_Synthetic_Data.xlsx to get association_rules.json and other data files
4. place association_rules.json and 4 other generated files in a folder named data, the data folder should be with main.py,llm.py, static,tools.py
