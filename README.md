# AgentAI

Created on: 2025-08-22

## Project Structure

### Directory Structure
```
├── ./
│   ├── reward_model_2_finetuning.ipynb
│   ├── pipeline_mcts_trees_generation.ipynb
│   ├── faiss_order_plan_retrieval_generator.ipynb
│   ├── pipeline_with_faiss_mcts_planner_debate_collector_parallel.ipynb
│   ├── demo_pipeline.ipynb
│   ├── final_pipeline_with_faiss_mcts_planner_rl_debate.ipynb
│   ├── pipeline.ipynb
│   ├── default.jupyterlab-workspace
│   ├── README.md
│   ├── Config
│   ├── debate_reward_modelling/
│   │   ├── debate_reward_model_data_extractor.ipynb
│   │   ├── utils.py
│   │   ├── multi_dimensional_score_to_single_score.ipynb
│   │   ├── debate_reward_model_training_data_embedding_generator.ipynb
│   │   ├── RewardMLP2.py
│   │   ├── label_generator.ipynb
│   │   └── debate_reward_model_training.ipynb
│   ├── mcts_planner/
│   │   ├── utils.py
│   │   ├── policy.py
│   │   ├── models.py
│   │   ├── planner_mcts_node.py
│   │   ├── planner_mcts.py
│   │   ├── RewardMLP.py
│   │   ├── environment.py
│   │   ├── reward_model.py
│   │   └── __init__.py
│   ├── autoevolve/
│   │   ├── models.py
│   │   ├── reasoning_modules.py
│   │   ├── main.py
│   │   └── __init__.py
│   ├── reward_modelling/
│   │   ├── reward_model_data_extractor.ipynb
│   │   ├── utils.py
│   │   ├── models.py
│   │   ├── planner_reward_model_training_data_embedding_generator.ipynb
│   │   ├── RewardMLP.py
│   │   └── planner_reward_model_training.ipynb
│   ├── pics/
│   │   ├── p2.png
│   │   ├── p3.png
│   │   ├── p4.png
│   │   ├── workflow.png
│   │   ├── p1.png
│   │   └── overflow.png
│   ├── judge_transcript_to_labels/
│   │   ├── judge_to_fraud_label_training.ipynb
│   │   ├── judge_to_fraud_label_training_data_embedding_generator_for_judge_orderstat_orderbasicinfo.ipynb
│   │   └── Judge_Transcripts_Extractor_For_Transcript_To_Label_Training.ipynb
│   ├── Weekly_Presentation_Slides/
│   │   ├── 31_July_2025.pptx
│   │   ├── 17_July_2025.pptx
│   │   ├── 9_July_2025.pptx
│   │   ├── 25_June_2025.pptx
│   │   ├── AS22_midterm_risagr.pptx
│   │   └── 23_July_2025.pptx
│   ├── rl_debate/
│   │   ├── utils.py
│   │   ├── offline_rl_training.py
│   │   ├── models.py
│   │   ├── RewardMLP3.py
│   │   └── rl_trajectory_pre_collection.ipynb
```