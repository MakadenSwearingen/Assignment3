#!/usr/bin/env python3
"""
Local GUI for the search engine (extra credit), built with tkinter.

Usage:
    python gui.py [--index-dir index_data]

Type a query and press Enter. Double-click a result to open it in a browser.
The ranking is the same search() used by the console interface.
"""

import argparse
import tkinter as tk
import webbrowser
from time import perf_counter
from tkinter import ttk

from search import open_index, search


class SearchApp:
    """A window with a query box, a status line and the list of results."""

    def __init__(self, root, engine):
        self.engine = engine  # (retriever, urls, norms, pagerank) from open_index
        self.urls = []  # URLs of the results on screen, in list order

        root.title("UCI ICS Search Engine")
        root.geometry("900x420")

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.query = tk.StringVar()
        entry = ttk.Entry(bar, textvariable=self.query, font=("Segoe UI", 12))
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda _event: self.run_search())
        entry.focus()
        ttk.Label(bar, text="Results:").pack(side="left", padx=(8, 2))
        self.top_k = tk.StringVar(value="10")
        ttk.Spinbox(bar, from_=1, to=50, width=4, textvariable=self.top_k).pack(side="left")
        ttk.Button(bar, text="Search", command=self.run_search).pack(side="left", padx=(8, 0))

        self.status = tk.StringVar(
            value=f"{len(engine[1])} documents indexed. Double-click a result to open it."
        )
        ttk.Label(root, textvariable=self.status, padding=(8, 0)).pack(anchor="w")

        self.results = tk.Listbox(root, font=("Consolas", 10), activestyle="none")
        self.results.pack(fill="both", expand=True, padx=8, pady=8)
        self.results.bind("<Double-Button-1>", self.open_selected)

    def run_search(self):
        """Search for the text in the query box and list the ranked results."""
        query = self.query.get().strip()
        if not query:
            return
        top_k = int(self.top_k.get()) if self.top_k.get().isdigit() else 10

        retriever, doc_urls, doc_norms, pagerank = self.engine
        start = perf_counter()
        total, results = search(query, retriever, doc_urls, doc_norms, top_k, pagerank)
        elapsed_ms = (perf_counter() - start) * 1000

        self.results.delete(0, "end")
        self.urls = [url for _score, _doc_id, url in results]
        for rank, (score, _doc_id, url) in enumerate(results, start=1):
            self.results.insert("end", f"{rank:>2}. {url}   (score {score:.3f})")
        self.status.set(
            f"{total} matching document(s) for '{query}' ({elapsed_ms:.1f} ms)"
        )

    def open_selected(self, _event=None):
        """Open the double-clicked result in the default web browser."""
        selection = self.results.curselection()
        if selection:
            webbrowser.open(self.urls[selection[0]])


def main():
    parser = argparse.ArgumentParser(description="UCI ICS search engine (GUI)")
    parser.add_argument(
        "--index-dir", default="index_data",
        help="Directory produced by indexer.py (default: index_data)",
    )
    args = parser.parse_args()

    engine = open_index(args.index_dir)
    root = tk.Tk()
    SearchApp(root, engine)
    root.mainloop()
    engine[0].close()


if __name__ == "__main__":
    main()
