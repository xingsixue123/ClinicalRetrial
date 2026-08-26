This is sub-README for faers data initialization.

Run faers_download.sh, download faers xmls from fis.fda.gov, may take 1h
bash faers_download.sh


Run faers_xml2csv.py, prepare tabular data, this may take 1h
python faers_xml2csv.py

Run faers_csv2encode.py, construct small encodes, may take 3h
python faers_csv2encode.py