# GUI Agent Benchmark Tasks

## Web (Microsoft Edge) - 10 tasks

| ID | Difficulty | Task Prompt | Notes |
|----|------------|-------------|-------|
| W1 | Easy | Open Microsoft Edge and go to `https://www.wikipedia.org/`. | |
| W2 | Easy | Search on Wikipedia for `computer vision` and open the article. | |
| W3 | Easy | Open a new tab and go to `https://www.bing.com/`, then search `Sejong University`. | |
| W4 | Easy | Bookmark the current page and name the bookmark `GUI-Test`. | |
| W5 | Medium | Search `GPU vs CPU` on Bing, open **three** results in **new tabs**, then switch through the tabs using keyboard shortcuts. | |
| W6 | Medium | Open `edge://settings/clearBrowserData`, clear browsing data for the **last hour**, then return to a normal tab. | |
| W7 | Medium | Download a small public PDF (any) and open it in a new tab from the downloads bar/panel. | Network needed |
| W8 | Hard | Open `edge://settings/privacy`, find the tracking prevention section, and set it to a different level than the current one. | UI grounding-heavy |
| W9 | Hard | Create a new Collection in Edge and add the current page to that collection. | UI grounding-heavy |
| W10 | Hard | Open the browser zoom menu, set zoom to **125%**, then reset back to **100%**. | Small controls |

## Microsoft PowerPoint - 10 tasks

| ID | Difficulty | Task Prompt | Notes |
|----|------------|-------------|-------|
| P1 | Easy | Open PowerPoint and create a new blank presentation. | |
| P2 | Easy | On the title slide, set the title to `GUI Agent Demo` and subtitle to `January 2026`. | |
| P3 | Easy | Insert a new slide (Title and Content) and add three bullet points: `Goal`, `Action`, `Review`. | |
| P4 | Easy | Insert a rectangle shape on the slide and change its fill color (any non-default color). | |
| P5 | Medium | Open `C:\GUIAgentTasks\ppt\starter.pptx`, add one new slide, then save as `starter_v2.pptx` in the same folder. | Requires starter.pptx |
| P6 | Medium | Insert an image from `C:\GUIAgentTasks\ppt\images\` onto the current slide and resize it to fit nicely. | Requires image folder |
| P7 | Medium | Apply a slide transition to the current slide and set a non-default duration (any). | Ribbon ops |
| P8 | Hard | Create a simple 2x3 table on a slide and fill it with short text labels. | Dense editing |
| P9 | Hard | Insert a chart (any type), edit the chart data to have at least 3 categories and 1 series, then close the data editor. | Sub-window/data editor |
| P10 | Hard | Export the presentation as a PDF into `C:\GUIAgentTasks\ppt\export\` (create the folder if needed). | Dialog + path |

## Microsoft Excel - 10 tasks

| ID | Difficulty | Task Prompt | Notes |
|----|------------|-------------|-------|
| E1 | Easy | Open Excel and create a new blank workbook. | |
| E2 | Easy | In column A, enter numbers 1 to 10 (one per row). | |
| E3 | Easy | In cell B1, type `Total`, and in B2 enter a SUM formula that sums A1 to A10. | |
| E4 | Easy | Format the header row (row 1) as bold and apply a background fill color. | |
| E5 | Medium | Open `C:\GUIAgentTasks\excel\sales.xlsx`, sort the table by the `Amount` column (largest to smallest). | Requires sales.xlsx |
| E6 | Medium | Create a column chart based on the first two columns of the data. | Range selection |
| E7 | Medium | Apply a filter to the header row and filter one column to show only a subset of values. | Filter UI |
| E8 | Hard | Create a PivotTable from the dataset (any layout) and place it on a new worksheet. | High failure rate |
| E9 | Hard | Apply conditional formatting to highlight cells above the average in a numeric column. | Menu depth |
| E10 | Hard | Import `C:\GUIAgentTasks\excel\raw.csv` into a new sheet, then remove duplicate rows based on one column. | Import flow + dedupe |



