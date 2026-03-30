# A Lightweight Model for Accurate Multi-View Hand Pose Recognition

<p align="center">

| [DOI](https://doi.org/https://www.scitepress.org/Link.aspx?doi=10.5220/0014235600004052) | [Scitepress](https://www.scitepress.org/https://www.scitepress.org/PublishedPapers/2026/142356/) |
| ----------------------- | ----------------------------------------- |

</p>
Welcome to the repository of the ICAART 2026 paper.
The authors are Artur Kadyrzhanov, Sergio Esteban-Romero, Manuel Gil-Martín, Marco Raoul Marini from Sapienza University of Rome, 
Italy and Universidad Politécnica de Madrid,Spain. 

## Setup
- Install Anaconda or Python 3.12
- Install the dependencies of the project using `pip install -r requirements.txt`
- Clone the repository: https://github.com/ArturKadyrzhan/lightweight_hand_pose_recognition.git
- To request access for the dataset, please contact: **kadyrzhanov.2000283@studenti.uniroma1.it**
- After obtaining the dataset, run preprocessing script: **leap2code.py**


## Model Architecture
<p align="center">
  <img src="images/figure/model.png" width="600"/>
</p>

## Training instructions proposed two approaches:
### CNN+MLP
```bash
  python updated_training.py       
```
### MLP
```bash
  python updated_landmarks_training.py       
```

## Results
<p align="center">
  <img src="images/results/table.png" width="600"/>
</p>



## Citing
If you want to cite our paper, please do it using the following format:
```bibtex
@conference{icaart26,
author={Artur Kadyrzhanov and Sergio Esteban-Romero and Manuel Gil-Martín and Marco Marini},
title={A Lightweight Model for Accurate Multi-View Hand Pose Recognition},
booktitle={Proceedings of the 18th International Conference on Agents and Artificial Intelligence - Volume 3: ICAART},
year={2026},
pages={2342-2349},
publisher={SciTePress},
organization={INSTICC},
doi={10.5220/0014235600004052},
isbn={978-989-758-796-2},
}
```
