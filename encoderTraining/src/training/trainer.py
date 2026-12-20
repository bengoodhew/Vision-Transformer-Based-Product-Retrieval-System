import time
import torch

def trainer(mocoTrainer, optimizer, criterion, evaluators, trainLoader, validationLoaders, useAMP, log, device, epochs, valOnly):
    """
    Training loop.

    Each epoch consists of:
        - training
        - queue and momentum updates
        - validation
        - evaluation
        - logging and checkpointing
    """

    start = time.time()
    for epoch in range(epochs):
            # -------------------------
            #          Training
            # -------------------------
        if not valOnly:
            mocoTrainer.train()
            for i, (x, y) in enumerate(trainLoader):
                x = x.to(device)
                y = y.to(device)
                optimizer.zero_grad()
                with torch.autocast(device_type = device.type, dtype = torch.bfloat16, enabled = useAMP):
                    embeddings, momentumEmbedding, queueEmbeddings, queueLabels = mocoTrainer(x)

                loss = criterion(embeddings, y, queueEmbeddings, queueLabels)

                loss.backward()
                optimizer.step()

                mocoTrainer.updateQueue(momentumEmbedding, label=y)
                # Queue and momentum encoder are updated after optimisation. Don't want the mometum and optimisation embedding for same labels.
                mocoTrainer.updateMomentum()

                if log:
                    log.log("trainLoss", loss)



        # -------------------------
        #         Validation
        # -------------------------
        mocoTrainer.eval()
        with torch.inference_mode():
            for validationLoader, evaluatorTypes in zip(validationLoaders, evaluators):
                for i, (x, y) in enumerate(validationLoader):
                    x = x.to(device)
                    y = y.to(device)

                    with torch.autocast(device_type = device.type, dtype = torch.bfloat16, enabled = useAMP):
                        embeddings, _, _, _ = mocoTrainer(x)
                        # embeddings = mocoTrainer(x)

                        for evaluator in evaluatorTypes:
                            evaluator.step(embeddings, y)
                
        # -------------------------
        #           Logging
        # -------------------------
        if log:
            for evaluatorTypes in evaluators:
                for evaluator in evaluatorTypes:
                    valScore = evaluator.eval()
                    valName = evaluator.getName()

                    log.logFullEpochStep(valName, valScore)

            log.endEpoch()
            
            if valOnly:
                print(f"epoch {epoch} with eval k=1: {(log.getLast('inDomain-top1k')):.6f}, k=5: {(log.getLast('inDomain-top5k')):.6f}, k=10: {(log.getLast('inDomain-top10k')):.6f} took {time.time()-start:.6f}")
                print(f"epoch {epoch} with eval k=1: {(log.getLast('phone-top1k')):.6f}, k=5: {(log.getLast('phone-top5k')):.6f}, k=10: {(log.getLast('phone-top10k')):.6f} took {time.time()-start:.6f}\n")
                            
            else:
                log.save(mocoTrainer.state_dict())
                print(f"epoch {epoch} with loss {log.getLast("trainLoss")} eval k=1: {(log.getLast('inDomain-top1k')):.6f}, k=5: {(log.getLast('inDomain-top5k')):.6f}, k=10: {(log.getLast('inDomain-top10k')):.6f} took {time.time()-start:.6f}")
                print(f"epoch {epoch} with eval k=1: {(log.getLast('phone-top1k')):.6f}, k=5: {(log.getLast('phone-top5k')):.6f}, k=10: {(log.getLast('phone-top10k')):.6f} took {time.time()-start:.6f}\n")
            
            start = time.time()
            