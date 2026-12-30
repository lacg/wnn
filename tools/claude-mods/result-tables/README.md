# result-tables

Draws a result table inside Claude's reply in the terminal, in the colours its script printed. The reply holds a code block with the language `result-table` and the name of one drawn table,
as `scripts/show_tables.sh` of the wnn repository prints it. The mod reads that file from `logs/controller/tick/shown/` and draws it line by line; the text is not changed. It only reads, and only from that folder.
