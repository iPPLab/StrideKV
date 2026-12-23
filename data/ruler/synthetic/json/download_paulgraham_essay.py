# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

import os
import shutil
import glob
import json
import signal
import urllib.request
import html2text
from bs4 import BeautifulSoup
from tqdm import tqdm

temp_folder_repo = 'essay_repo'
temp_folder_html = 'essay_html'
download_timeout_seconds = 30
os.makedirs(temp_folder_repo, exist_ok=True)
os.makedirs(temp_folder_html, exist_ok=True)


def _raise_download_timeout(signum, frame):
    del signum, frame
    raise TimeoutError(f"download exceeded {download_timeout_seconds} seconds")


signal.signal(signal.SIGALRM, _raise_download_timeout)

h = html2text.HTML2Text()
h.ignore_images = True
h.ignore_tables = True
h.escape_all = True
h.reference_links = False
h.mark_code = False

with open('PaulGrahamEssays_URLs.txt') as f:
    urls = [line.strip() for line in f]

github_mirror = os.environ.get('STRIDEKV_GITHUB_MIRROR', '').rstrip('/')
for url in tqdm(urls):
    download_url = (
        f'{github_mirror}/{url}' if github_mirror and url.startswith('https://github.com/') else url
    )
    if '.html' in url:
        filename = url.split('/')[-1].replace('.html', '.txt')
        output_path = os.path.join(temp_folder_html, filename)
        if os.path.exists(output_path):
            continue
        try:
            signal.alarm(download_timeout_seconds)
            with urllib.request.urlopen(download_url, timeout=download_timeout_seconds) as website:
                content = website.read().decode("unicode_escape", "utf-8")
                soup = BeautifulSoup(content, 'html.parser')
                specific_tag = soup.find('font')
                parsed = h.handle(str(specific_tag))

                with open(output_path, 'w') as file:
                    file.write(parsed)

        except Exception as e:
            print(f"Fail download {filename}, ({e})")
        finally:
            signal.alarm(0)

    else:
        filename = url.split('/')[-1]
        output_path = os.path.join(temp_folder_repo, filename)
        if os.path.exists(output_path):
            continue
        try:
            signal.alarm(download_timeout_seconds)
            with urllib.request.urlopen(download_url, timeout=download_timeout_seconds) as website:
                content = website.read().decode('utf-8')

            with open(output_path, 'w') as file:
                file.write(content)

        except Exception as e:
            print(f"Fail download {filename}, ({e})")
        finally:
            signal.alarm(0)

files_repo = glob.glob(os.path.join(temp_folder_repo,'*.txt'))
files_html = glob.glob(os.path.join(temp_folder_html,'*.txt'))
print(f'Download {len(files_repo)} essays from `https://github.com/gkamradt/LLMTest_NeedleInAHaystack/`')
print(f'Download {len(files_html)} essays from `http://www.paulgraham.com/`')

text = ""
for file in files_repo + files_html:
    with open(file, 'r') as f:
        text += f.read()

with open('PaulGrahamEssays.json', 'w') as f:
    json.dump({"text": text}, f)


shutil.rmtree(temp_folder_repo)
shutil.rmtree(temp_folder_html)
