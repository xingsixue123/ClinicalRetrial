# Retrial_Agent.py
# main driver script for the Clinical Trial Iterative Pipeline
import pandas as pd
import argparse
import json
import os
import sys
from collections import defaultdict

cwd_path = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.dirname(cwd_path)
sys.path.insert(0, project_root)

from agents_base.LLM_Agent import LLMAgent
from utils.agent_utils import ReTrialChain, ModelConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Clinical Trial Iterative Pipeline")
    parser.add_argument(
        "--max_aspects",
        type=int,
        default=5,
        help="Maximum number of aspects to select"
    )
    parser.add_argument(
        "--num_augment",
        type=int,
        default=3,
        help="Number of augmentations per aspect"
    )
    parser.add_argument(
        "--num_iterations",
        type=int,
        default=5,
        help="Number of iterations (1 = COT baseline, 2+ = reward-based learning)"
    )
    parser.add_argument(
        "--skip_validation",
        action="store_true",
        help="Skip validation step (faster but may include unsafe augmentations)"
    )
    parser.add_argument(
        "--task_type",
        type=str,
        default="enrollment",
        help="Type of task to perform, one among ['enrollment', 'safety', 'efficacy']"
    )
    parser.add_argument(
        "--enable_global_pool",
        action="store_true",
        default=True,
        help="Enable global knowledge pool for cross-trial learning (default: True)"
    )
    parser.add_argument(
        "--no_global_pool",
        dest="enable_global_pool",
        action="store_false",
        help="Disable global knowledge pool (restores wo_mem pipeline bit-identically)"
    )

    return parser.parse_args()




enrollment_ids = [
   "NCT00907985",   
    "NCT02032862",   
    "NCT01773083",
    "NCT00595530",
    "NCT01314092",
    "NCT03065218",
    "NCT02629822",
    "NCT00491907",
    "NCT00003487",
    "NCT04508140",
    "NCT00257309",
    "NCT00003496",
    "NCT00144378",
    "NCT01960426",
    "NCT02281799",
    "NCT00774033",
    "NCT00175604",
    "NCT01891500",
    "NCT04220008",
    "NCT01865253",
  ]

safety_ids = [
    "NCT00294723",
    "NCT02172131",
    "NCT04199585",
    "NCT01379534",
    "NCT00003625",
    "NCT00708799",
    "NCT00658008",
    "NCT01077531",
    "NCT00485472",
    "NCT00688597",
    "NCT00416598",
    "NCT02670330",
    "NCT02090283",
    "NCT01204853",
    "NCT01481610",
    "NCT05794672",
    "NCT01217814",
    "NCT00582114",
    "NCT04341493",
    "NCT01146795"
  ]

efficacy_ids = [
    "NCT02216097",
    "NCT01254656",
    "NCT01944943",
    "NCT02227576",
    "NCT00348894",
    "NCT00431912",
    "NCT02614131",
    "NCT01816789",
    "NCT00298688",
    "NCT01319565",
    "NCT03535675",
    "NCT03736967",
    "NCT00361114",
    "NCT01125566",
    "NCT00725725",
    "NCT03662074",
    "NCT00449150",
    "NCT00102791",
    "NCT00748124",
    "NCT02260648",
]



ids = enrollment_ids

# ids = safety_ids
# ids = efficacy_ids


if __name__ == '__main__':
    
    args = parse_args()
    
    if args.task_type not in ['enrollment', 'safety', 'efficacy']:
        raise ValueError(f"Invalid task_type: {args.task_type}. Must be one of ['enrollment', 'safety', 'efficacy']")
    
    # Import agents based on task type
    if args.task_type == "enrollment":
        from agents_enrollment.Analysis_Agent import AnalysisAgent
        from agents_enrollment.Augment_Agent import AugmentAgent
        from agents_enrollment.Validator_Agent import ValidatorAgent
        from agents_enrollment.Exploration_Agent import ExplorationAgent
        if args.enable_global_pool:
            from agents_enrollment.global_knowledge_pool import GlobalKnowledgePool
    elif args.task_type == "safety":
        from agents_safety.Analysis_Agent import AnalysisAgent
        from agents_safety.Augment_Agent import AugmentAgent
        from agents_safety.Validator_Agent import ValidatorAgent
        from agents_safety.Exploration_Agent import ExplorationAgent
        if args.enable_global_pool:
            from agents_safety.global_knowledge_pool import GlobalKnowledgePool
    elif args.task_type == "efficacy":
        from agents_efficacy.Analysis_Agent import AnalysisAgent
        from agents_efficacy.Augment_Agent import AugmentAgent
        from agents_efficacy.Validator_Agent import ValidatorAgent
        from agents_efficacy.Exploration_Agent import ExplorationAgent
        if args.enable_global_pool:
            from agents_efficacy.global_knowledge_pool import GlobalKnowledgePool
        
    if args.task_type == "enrollment":
        ids = enrollment_ids
    elif args.task_type == "safety":
        ids = safety_ids
    elif args.task_type == "efficacy":
        ids = efficacy_ids
    
    # ========================================================================
    # INITIALIZE GLOBAL KNOWLEDGE POOL (OPTIONAL)
    # ========================================================================
    global_pool = None
    if args.enable_global_pool:
        global_pool_path = f'./saves/{args.task_type}/global_knowledge_pool.json'
        global_pool = GlobalKnowledgePool.load(global_pool_path)
        
        print(f"\n{'='*80}")
        print("GLOBAL KNOWLEDGE POOL")
        print(f"{'='*80}")
        print(f"Path: {global_pool_path}")
        print(f"Trials processed: {global_pool.trials_processed}")
        print(f"Patterns: {len(global_pool.patterns)}")
        print(f"Cached strategies: {len(global_pool.strategy_cache)}")
        print(f"{'='*80}\n")
    
    # Path to CSV
    path = 'data/clinicaltrial/csv/trial-failure-reason-identification/merge/all_phases_merged.csv'
    
    # Load CSV
    df = pd.read_csv(path)
    
    print(f"\n{'='*80}")
    print("CLINICAL TRIAL ITERATIVE PIPELINE")
    print(f"{'='*80}")
    print(f"Max Aspects: {args.max_aspects}")
    print(f"Augmentations per Aspect: {args.num_augment}")
    print(f"Iterations: {args.num_iterations}")
    print(f"Validation: {'DISABLED' if args.skip_validation else 'ENABLED'}")
    print(f"Global Pool: {'ENABLED' if args.enable_global_pool else 'DISABLED'}")
    print(f"{'='*80}\n")
    
    for index, row in df.iterrows():
        # Parse row data
        row_dict = {
            "nct_id": row.nctid if hasattr(row, 'nctid') else "NCT_UNKNOWN",
            "date": row['start_date'],
            "phase": row['phase'],
            "intervention/intervention_name": row["intervention/intervention_name"],
            "condition": row["condition"],
            "eligibility/inclusion_criteria": eval(row['eligibility/incl_text/without_age']) if isinstance(row['eligibility/incl_text/without_age'], str) else row['eligibility/incl_text/without_age'],
            "eligibility/exclusion_criteria": eval(row['eligibility/excl_text/without_age']) if isinstance(row['eligibility/excl_text/without_age'], str) else row['eligibility/excl_text/without_age'],
            "summary": row['brief_summary/textblock'],
            "target_primary_outcome": row["primary_outcome"],
            "dosage": row["dosage"],
            "adverse_events": row["adverse_events"],
            "failure_reason": row["failure_reason"]
        }
        
        # TrialBench label incorrectness. For these two trials the dataset's
        # failure_reason disagrees with the registry record:
        #   NCT00850993 - labelled "Others", but the registry gives
        #                 "To redefine study population" as the stop reason.
        #   NCT00294723 - labelled "safety", but the registry gives
        #                 termination for insufficient subjects.
        # Both are enrollment failures, so the label is corrected here to
        # route the trial to the failure mode its record actually describes.
        FAILURE_REASON_OVERRIDES = {
            "NCT00850993": "enrollment",
            "NCT00294723": "enrollment",
        }
        if row_dict["nct_id"] in FAILURE_REASON_OVERRIDES:
            row_dict["failure_reason"] = FAILURE_REASON_OVERRIDES[row_dict["nct_id"]]
        
        # Filter by test IDs
        if row_dict['nct_id'] not in ids:
            continue
        
        nct_id = row_dict['nct_id']
        
        print(f"\n{'='*80}")
        print(f"PROCESSING TRIAL: {nct_id}")
        print(f"{'='*80}")
        print(f"Condition: {row_dict['condition']}")
        print(f"Failure Reason: {row_dict['failure_reason']}")
        print(f"Intervention: {row_dict['intervention/intervention_name']}")
        
        # ====================================================================
        # RESUME DETECTION: find last completed iteration
        # ====================================================================
        start_iteration = 1
        all_iterations_stats = []
        
        for check_iter in range(1, args.num_iterations + 1):
            rewarded_path = f'./results/{args.task_type}/{nct_id}/iter{check_iter}/augmented/rewards/{nct_id}_reasoning_chain_rewarded.json'
            stats_path = f'./results/{args.task_type}/{nct_id}/iter{check_iter}/iter{check_iter}_pipeline_stats.json'
            
            if os.path.exists(rewarded_path) and os.path.exists(stats_path):
                # This iteration is complete — load its stats and skip it
                with open(stats_path, 'r') as f:
                    saved_stats = json.load(f)
                all_iterations_stats.append(saved_stats)
                start_iteration = check_iter + 1
                print(f"  [RESUME] Iteration {check_iter} already complete (rewarded chain + stats found)")
            else:
                break  # First incomplete iteration found
        
        if start_iteration > args.num_iterations:
            print(f"\n✓ All {args.num_iterations} iterations already complete for {nct_id}, skipping.")
            continue
        
        if start_iteration > 1:
            print(f"\n[RESUME] Resuming {nct_id} from iteration {start_iteration} (iterations 1-{start_iteration - 1} already done)")
            print(f"[RESUME] Pre-loaded {len(all_iterations_stats)} existing iteration stats")
        
        # ====================================================================
        # ITERATION LOOP
        # ====================================================================
        
        retrial_chain = None
        
        for iteration in range(start_iteration, args.num_iterations + 1):
            print(f"\n{'='*80}")
            print(f"ITERATION {iteration}/{args.num_iterations}")
            print(f"{'='*80}")
            
            # Setup directories
            iter_dir = f'./results/{args.task_type}/{nct_id}/iter{iteration}'
            os.makedirs(iter_dir, exist_ok=True)
            
            # Model config (shared across all agents in this iteration)
            model_config = ModelConfig(
                model_name="gpt-4o-mini",
                model_temperature=0.7
            )
            
            # ================================================================
            # LOAD PREVIOUS ITERATION RULES (if iteration > 1)
            # ================================================================
            prev_analysis_rules_path = None
            prev_augment_rules_path = None
            
            if iteration > 1:
                prev_iter_rewards_dir = f'./results/{args.task_type}/{nct_id}/iter{iteration-1}/augmented/rewards'
                prev_analysis_rules_path = os.path.join(prev_iter_rewards_dir, "analysis_rules.json")
                prev_augment_rules_path = os.path.join(prev_iter_rewards_dir, "augment_rules.json")
                
                # Check if files exist
                if not os.path.exists(prev_analysis_rules_path):
                    print(f"\n⚠ WARNING: Analysis rules not found: {prev_analysis_rules_path}")
                    prev_analysis_rules_path = None
                
                if not os.path.exists(prev_augment_rules_path):
                    print(f"\n⚠ WARNING: Augment rules not found: {prev_augment_rules_path}")
                    prev_augment_rules_path = None
            
            # ================================================================
            # INITIALIZE/RESET CHAIN
            # ================================================================
            if iteration == start_iteration:
                # First iteration of this run - create new chain
                retrial_chain = ReTrialChain(
                    trial_data=row_dict,
                    model_config=model_config
                )
            else:
                # Subsequent iterations - reset aspects but keep trial data
                retrial_chain.aspect_li = []
                retrial_chain.failure_analysis = ""
                retrial_chain.react_reasoning = None
                retrial_chain.trial_context = None
                retrial_chain.model_config = model_config
            
            # ================================================================
            # STEP 1: ANALYSIS AGENT (fresh LLM)
            # ================================================================
            print(f"\n{'='*80}")
            print(f"STEP 1: ANALYSIS AGENT (Iteration {iteration})")
            print(f"{'='*80}")
            
            # Create fresh LLM agent for Analysis
            llm_analysis = LLMAgent(
                model="gpt-4o-mini",
                temperature=0.7,
                system_prompt="You are a clinical trial design expert analyzing eligibility criteria failures.",
                max_iterations=3
            )
            analysis_agent = AnalysisAgent(llm_analysis, max_aspects=args.max_aspects)
            
            # Pass global_pool every iter when enabled (pool calibration + rotation +
            # memory-guided expansion all need it at Step-3/Step-5 on every iter, not
            # just iter1). When disabled (wo_mem), None is passed as before.
            selected_aspects = analysis_agent.execute(
                retrial_chain,
                prev_rules_path=prev_analysis_rules_path,
                global_pool=global_pool if args.enable_global_pool else None,
                iteration=iteration,
            )

            # Debug print
            if args.enable_global_pool:
                if iteration == 1 and global_pool:
                    print(f"  [WARM-START] Using global pool ({global_pool.trials_processed} trials, {len(global_pool.patterns)} patterns)")
                elif iteration > 1 and prev_analysis_rules_path:
                    print(f"  [WITHIN-TRIAL] Using trial-specific rules from iteration {iteration-1}")
                else:
                    print(f"  [COLD] No warm-start or previous rules available")
            
            # Get stats and cleanup
            analysis_tokens = llm_analysis.get_statistics()
            
            llm_analysis = None  # Release memory
            
            if len(retrial_chain.aspect_li) == 0:
                print(f"\n⚠ WARNING: No aspects selected in iteration {iteration}")
                print(f"⚠ Stopping iteration loop")
                break
            
            # ================================================================
            # STEP 2: AUGMENT AGENT (fresh LLM)
            # ================================================================
            print(f"\n{'='*80}")
            print(f"STEP 2: AUGMENT AGENT (Iteration {iteration})")
            print(f"{'='*80}")
            
            # Create fresh LLM agent for Augment
            llm_augment = LLMAgent(
                model="gpt-4o-mini",
                temperature=0.7,
                system_prompt="You are a clinical trial design expert generating augmentation variations.",
                max_iterations=3
            )
            augment_agent = AugmentAgent(llm_augment)
            
            # Pass global_pool only if enabled
            augment_agent.execute(
                retrial_chain, 
                num_augment=args.num_augment, 
                prev_rules_path=prev_augment_rules_path,
                global_pool=global_pool if args.enable_global_pool else None
            )
            
            # Get stats and cleanup
            augment_tokens = llm_augment.get_statistics()
            llm_augment = None  # Release memory
            
            # ================================================================
            # STEP 3: SAVE ORIGINAL CHAIN
            # ================================================================
            retrial_chain.to_json(path=iter_dir)
            original_json_path = os.path.join(iter_dir, f"{nct_id}_reasoning_chain.json")
            print(f"\n✓ Original chain saved: {original_json_path}")
            
            # Get stats before validation
            num_aspects_before = len(retrial_chain.aspect_li)
            num_augments_before = sum(len(a.augment.augment_val_li) for a in retrial_chain.aspect_li)
            

            # ================================================================
            # STEP 4: VALIDATOR AGENT (fresh LLM)
            # ================================================================
            validator_tokens = {
                "prompt_cost": 0,
                "completion_cost": 0,
                "total_cost": 0,
                "total_tokens": 0,
                "messages_count": 0
            }
            
            if not args.skip_validation:
                print(f"\n{'='*80}")
                print(f"STEP 4: VALIDATOR AGENT (Iteration {iteration})")
                print(f"{'='*80}")
                
                # Create fresh LLM agent for Validator
                llm_validator = LLMAgent(
                    model="gpt-4o-mini",
                    temperature=0.7,
                    system_prompt="You are a clinical trial safety expert validating augmentations.",
                    max_iterations=3
                )
                validator_agent = ValidatorAgent(llm_validator, date=row_dict['date'])
                
                pruned_json_path = validator_agent.execute(
                    original_json_path=original_json_path,
                    output_dir=iter_dir
                )
                
                # Get stats and cleanup
                validator_tokens = llm_validator.get_statistics()
                llm_validator = None  # Release memory
                
                # Load the pruned chain back into memory
                with open(pruned_json_path, 'r') as f:
                    pruned_chain_dict = json.load(f)
                
                # Get stats after validation
                num_aspects_after = len(pruned_chain_dict["aspect_li"])
                num_augments_after = sum(
                    len(a["augment"]["augment_val_li"]) 
                    for a in pruned_chain_dict["aspect_li"]
                )
                
                print(f"\n  Validation Impact:")
                print(f"    Aspects: {num_aspects_before} → {num_aspects_after}")
                print(f"    Augmentations: {num_augments_before} → {num_augments_after}")
                
                print(f"\n✓ Pruned chain saved: {pruned_json_path}")
                
            else:
                print(f"\n⚠ Validation skipped (--skip_validation flag)")
                pruned_json_path = original_json_path
                pruned_chain_dict = retrial_chain.to_dict()
                

            
            # ================================================================
            # STEP 5: EXPLORATION AGENT (fresh LLM)
            # ================================================================
            exploration_tokens = {
                "prompt_cost": 0,
                "completion_cost": 0,
                "total_cost": 0,
                "total_tokens": 0,
                "messages_count": 0
            }
            
            print(f"\n{'='*80}")
            print(f"STEP 5: EXPLORATION AGENT (Iteration {iteration})")
            print(f"{'='*80}")
            

            
            if len(pruned_chain_dict["aspect_li"]) == 0:
                print(f"\n⚠ WARNING: No valid aspects remaining after validation!")
                print(f"⚠ Skipping exploration for iteration {iteration}")
                break
            
            augment_save_dir = os.path.join(iter_dir, "augmented")
            
            # Get previous rewarded chain path (for historical augmentations)
            prev_rewarded_chain_path = None
            if iteration > 1:
                prev_iter_rewards_dir = f'./results/{args.task_type}/{nct_id}/iter{iteration-1}/augmented/rewards'
                prev_rewarded_chain_path = os.path.join(prev_iter_rewards_dir, f"{nct_id}_reasoning_chain_rewarded.json")
                
                if not os.path.exists(prev_rewarded_chain_path):
                    print(f"\n⚠ WARNING: Previous rewarded chain not found: {prev_rewarded_chain_path}")
                    prev_rewarded_chain_path = None
            
            # Create fresh LLM agent for Exploration
            llm_exploration = LLMAgent(
                model="gpt-4o-mini",
                temperature=0.7,
                system_prompt="You are a clinical trial expert distilling patterns from reward data.",
                max_iterations=3
            )
            exploration_agent = ExplorationAgent(llm_exploration)
            # Gate cumulative_selected tracking on pool enablement. wo_mem: False
            # (analysis_rules.json byte-identical to vanilla).
            exploration_agent.write_cumulative_selected = args.enable_global_pool

            ranked_df = exploration_agent.execute(
                pruned_chain_path=pruned_json_path,
                output_dir=augment_save_dir,
                iteration=iteration,
                prev_rewarded_chain_path=prev_rewarded_chain_path
            )
            
            # Get stats and cleanup
            exploration_tokens = llm_exploration.get_statistics()
            llm_exploration = None  # Release memory
            
            print(f"\n  Iteration {iteration} Results:")
            print(f"    Original prob: {ranked_df.iloc[0]['pred_prob']:.4f}")
            print(f"    Best prob: {ranked_df['pred_prob'].max():.4f}")
            print(f"    Improvement: {ranked_df['pred_prob'].max() - ranked_df.iloc[0]['pred_prob']:.4f}")
            
            # ================================================================
            # SAVE ITERATION STATS (with per-agent breakdown)
            # ================================================================
            iter_stats = {
                "iteration": iteration,
                "num_aspects": len(pruned_chain_dict["aspect_li"]),
                "num_augmentations": sum(len(a["augment"]["augment_val_li"]) for a in pruned_chain_dict["aspect_li"]),
                "original_prob": float(ranked_df.iloc[0]['pred_prob']),
                "best_prob": float(ranked_df['pred_prob'].max()),
                "improvement": float(ranked_df['pred_prob'].max() - ranked_df.iloc[0]['pred_prob']),
                "token_usage": {
                    "analysis_agent": {
                        "prompt_cost": analysis_tokens["prompt_cost"],
                        "completion_cost": analysis_tokens["completion_cost"],
                        "total_cost": analysis_tokens["total_cost"],
                        "total_tokens": analysis_tokens["total_tokens"],
                        "messages_count": analysis_tokens["messages_count"]
                    },
                    "augment_agent": {
                        "prompt_cost": augment_tokens["prompt_cost"],
                        "completion_cost": augment_tokens["completion_cost"],
                        "total_cost": augment_tokens["total_cost"],
                        "total_tokens": augment_tokens["total_tokens"],
                        "messages_count": augment_tokens["messages_count"]
                    },
                    "validator_agent": {
                        "prompt_cost": validator_tokens.get("prompt_cost", 0),
                        "completion_cost": validator_tokens.get("completion_cost", 0),
                        "total_cost": validator_tokens.get("total_cost", 0),
                        "total_tokens": validator_tokens.get("total_tokens", 0),
                        "messages_count": validator_tokens.get("messages_count", 0)
                    },
                    "exploration_agent": {
                        "prompt_cost": exploration_tokens.get("prompt_cost", 0),
                        "completion_cost": exploration_tokens.get("completion_cost", 0),
                        "total_cost": exploration_tokens.get("total_cost", 0),
                        "total_tokens": exploration_tokens.get("total_tokens", 0),
                        "messages_count": exploration_tokens.get("messages_count", 0)
                    },
                    "iteration_total": {
                        "prompt_cost": (
                            analysis_tokens["prompt_cost"] +
                            augment_tokens["prompt_cost"] +
                            validator_tokens.get("prompt_cost", 0) +
                            exploration_tokens.get("prompt_cost", 0)
                        ),
                        "completion_cost": (
                            analysis_tokens["completion_cost"] +
                            augment_tokens["completion_cost"] +
                            validator_tokens.get("completion_cost", 0) +
                            exploration_tokens.get("completion_cost", 0)
                        ),
                        "total_cost": (
                            analysis_tokens["total_cost"] +
                            augment_tokens["total_cost"] +
                            validator_tokens.get("total_cost", 0) +
                            exploration_tokens.get("total_cost", 0)
                        ),
                        "total_tokens": (
                            analysis_tokens["total_tokens"] +
                            augment_tokens["total_tokens"] +
                            validator_tokens.get("total_tokens", 0) +
                            exploration_tokens.get("total_tokens", 0)
                        )
                    }
                }
            }
            
            all_iterations_stats.append(iter_stats)
            
            iter_stats_path = os.path.join(iter_dir, f"iter{iteration}_pipeline_stats.json")
            with open(iter_stats_path, 'w') as f:
                json.dump(iter_stats, f, indent=2)
            
            print(f"\n✓ Iteration {iteration} stats saved: {iter_stats_path}")
            
            # Display token usage
            print(f"\n  Token Usage (Iteration {iteration}):")
            print(f"    Analysis Agent: {iter_stats['token_usage']['analysis_agent']['total_tokens']:,} tokens (${iter_stats['token_usage']['analysis_agent']['total_cost']:.6f})")
            print(f"    Augment Agent: {iter_stats['token_usage']['augment_agent']['total_tokens']:,} tokens (${iter_stats['token_usage']['augment_agent']['total_cost']:.6f})")
            print(f"    Validator Agent: {iter_stats['token_usage']['validator_agent']['total_tokens']:,} tokens (${iter_stats['token_usage']['validator_agent']['total_cost']:.6f})")
            print(f"    Exploration Agent: {iter_stats['token_usage']['exploration_agent']['total_tokens']:,} tokens (${iter_stats['token_usage']['exploration_agent']['total_cost']:.6f})")
            print(f"    Iteration Total: {iter_stats['token_usage']['iteration_total']['total_tokens']:,} tokens (${iter_stats['token_usage']['iteration_total']['total_cost']:.6f})")
        
        # ====================================================================
        # FINAL: AGGREGATE STATISTICS
        # ====================================================================
        print(f"\n{'='*80}")
        print("OVERALL TRIAL STATISTICS")
        print(f"{'='*80}")
        
        # Aggregate token usage and costs across all iterations
        total_analysis_tokens = sum(s["token_usage"]["analysis_agent"]["total_tokens"] for s in all_iterations_stats)
        total_analysis_cost = sum(s["token_usage"]["analysis_agent"]["total_cost"] for s in all_iterations_stats)
        
        total_augment_tokens = sum(s["token_usage"]["augment_agent"]["total_tokens"] for s in all_iterations_stats)
        total_augment_cost = sum(s["token_usage"]["augment_agent"]["total_cost"] for s in all_iterations_stats)
        
        total_validator_tokens = sum(s["token_usage"]["validator_agent"]["total_tokens"] for s in all_iterations_stats)
        total_validator_cost = sum(s["token_usage"]["validator_agent"]["total_cost"] for s in all_iterations_stats)
        
        total_exploration_tokens = sum(s["token_usage"]["exploration_agent"]["total_tokens"] for s in all_iterations_stats)
        total_exploration_cost = sum(s["token_usage"]["exploration_agent"]["total_cost"] for s in all_iterations_stats)
        
        total_all_tokens = total_analysis_tokens + total_augment_tokens + total_validator_tokens + total_exploration_tokens
        total_all_cost = total_analysis_cost + total_augment_cost + total_validator_cost + total_exploration_cost
        
        overall_stats = {
            "nct_id": nct_id,
            "num_iterations_completed": len(all_iterations_stats),
            "iterations": all_iterations_stats,
            "aggregated_token_usage": {
                "analysis_agent": {
                    "total_tokens": total_analysis_tokens,
                    "total_cost": total_analysis_cost,
                    "percentage_tokens": round(100 * total_analysis_tokens / total_all_tokens, 2) if total_all_tokens > 0 else 0,
                    "percentage_cost": round(100 * total_analysis_cost / total_all_cost, 2) if total_all_cost > 0 else 0
                },
                "augment_agent": {
                    "total_tokens": total_augment_tokens,
                    "total_cost": total_augment_cost,
                    "percentage_tokens": round(100 * total_augment_tokens / total_all_tokens, 2) if total_all_tokens > 0 else 0,
                    "percentage_cost": round(100 * total_augment_cost / total_all_cost, 2) if total_all_cost > 0 else 0
                },
                "validator_agent": {
                    "total_tokens": total_validator_tokens,
                    "total_cost": total_validator_cost,
                    "percentage_tokens": round(100 * total_validator_tokens / total_all_tokens, 2) if total_all_tokens > 0 else 0,
                    "percentage_cost": round(100 * total_validator_cost / total_all_cost, 2) if total_all_cost > 0 else 0
                },
                "exploration_agent": {
                    "total_tokens": total_exploration_tokens,
                    "total_cost": total_exploration_cost,
                    "percentage_tokens": round(100 * total_exploration_tokens / total_all_tokens, 2) if total_all_tokens > 0 else 0,
                    "percentage_cost": round(100 * total_exploration_cost / total_all_cost, 2) if total_all_cost > 0 else 0
                },
                "total_all_iterations": {
                    "total_tokens": total_all_tokens,
                    "total_cost": total_all_cost
                }
            }
        }
        
        # Save overall stats
        overall_stats_dir = f'./results/{args.task_type}/{nct_id}'
        os.makedirs(overall_stats_dir, exist_ok=True)
        overall_stats_path = os.path.join(overall_stats_dir, f"{nct_id}_overall_stats.json")
        with open(overall_stats_path, 'w') as f:
            json.dump(overall_stats, f, indent=2)
        
        print(f"\nToken Usage Summary:")
        print(f"  Analysis Agent: {total_analysis_tokens:,} tokens (${total_analysis_cost:.6f}) - {overall_stats['aggregated_token_usage']['analysis_agent']['percentage_cost']}% of cost")
        print(f"  Augment Agent: {total_augment_tokens:,} tokens (${total_augment_cost:.6f}) - {overall_stats['aggregated_token_usage']['augment_agent']['percentage_cost']}% of cost")
        print(f"  Validator Agent: {total_validator_tokens:,} tokens (${total_validator_cost:.6f}) - {overall_stats['aggregated_token_usage']['validator_agent']['percentage_cost']}% of cost")
        print(f"  Exploration Agent: {total_exploration_tokens:,} tokens (${total_exploration_cost:.6f}) - {overall_stats['aggregated_token_usage']['exploration_agent']['percentage_cost']}% of cost")
        print(f"  Total: {total_all_tokens:,} tokens (${total_all_cost:.6f})")
        
        print(f"\n✓ Overall stats saved: {overall_stats_path}")
        
        # ====================================================================
        # MERGE TRIAL INTO GLOBAL POOL (only if enabled)
        # ====================================================================
        if args.enable_global_pool and len(all_iterations_stats) > 0:
            print(f"\n{'='*80}")
            print("MERGING TRIAL INTO GLOBAL POOL")
            print(f"{'='*80}")
            
            # Path to final iteration's rewarded chain
            final_iteration = len(all_iterations_stats)
            rewarded_chain_path = f'./results/{args.task_type}/{nct_id}/iter{final_iteration}/augmented/rewards/{nct_id}_reasoning_chain_rewarded.json'
            
            if os.path.exists(rewarded_chain_path):
                # Create fresh LLM for distillation
                llm_distill = LLMAgent(
                    model="gpt-4o-mini",
                    temperature=0.7,
                    system_prompt="You are a clinical trial expert extracting patterns from reward data.",
                    max_iterations=3
                )
                
                global_pool.merge_trial(
                    nct_id=nct_id,
                    rewarded_chain_path=rewarded_chain_path,
                    llm_agent=llm_distill,
                    task_type=args.task_type
                )
                
                # Save updated pool
                global_pool.save(global_pool_path)
                print(f"✓ Global pool updated and saved: {global_pool_path}")
                
                llm_distill = None  # Release memory
            else:
                print(f"⚠ WARNING: Rewarded chain not found: {rewarded_chain_path}")
                print(f"⚠ Skipping global pool merge for {nct_id}")
        
        print(f"\n{'='*80}")
        print(f"COMPLETED: {nct_id} ({len(all_iterations_stats)} iterations)")
        print(f"{'='*80}\n")
    
    # ========================================================================
    # FINAL GLOBAL POOL SUMMARY (only if enabled)
    # ========================================================================
    if args.enable_global_pool:
        print(f"\n{'='*80}")
        print("FINAL GLOBAL KNOWLEDGE POOL SUMMARY")
        print(f"{'='*80}")
        
        global_pool.print_summary()
        
        # Save final state
        global_pool.save(global_pool_path)
        print(f"✓ Final global pool saved: {global_pool_path}")
        print(f"{'='*80}\n")