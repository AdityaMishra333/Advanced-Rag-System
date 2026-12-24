with open("dataset/sherlock_holmes.txt", "r", encoding="utf-8") as file:
    text = file.read()

first_text = text.find("A SCANDAL IN BOHEMIA")

subset = text[first_text:]
remove_edges = subset.strip()
splitting = remove_edges.split("\n\n")

clean = []
for i in splitting:
    tidy = " ".join(i.split())
    if tidy :
        clean.append(tidy)

more_clean = []

for i in clean:
    if i.startswith(("Table of contents", "CHAPTER", "-----")):
        continue
    more_clean.append(i)

print(more_clean[:3])
print(more_clean[-1])
print(len(more_clean))