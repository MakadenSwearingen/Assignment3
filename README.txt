UCI ICS Search Engine - CS121 Assignment 3 (Developer option)

Run all commands from this project folder. Requires Python 3.10+.

1. Install dependencies
       pip install -r requirements.txt

2. Build the index (unzip developer.zip first; <DEV> is its DEV folder)
       python indexer.py <DEV> --clean
   Writes the index to ./index_data (takes about 15-30 minutes).
   --clean deletes an old ./index_data first.

3. Compute PageRank (optional, about 4 minutes)
       python page_rank.py <DEV>
   Search uses it automatically when present.

4. Search
   Console:  python search.py
             Type a query at the "Search>" prompt, e.g. "machine learning".
             Type "exit" to quit.
             One query and exit: python search.py --query "cristina lopes"
             Show N results:     python search.py --top-k N
   GUI:      python gui.py
             Type a query and press Enter. Double-click a result to open it.
   If the index is not in ./index_data, add --index-dir DIR to any command
   in steps 3-4.

5. Tests (optional)
       python -m pytest
