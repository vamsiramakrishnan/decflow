use decflow_core::{
    sha256_hex, DecisionAnswer, DecisionProvider, DecisionQuestion, DecisionRequest, DecisionResponse, FrontierProvider,
    FrontierRequest, FrontierResponse, Input, ProviderError,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

/// How long a request waits for others to share its call.
const PATIENCE: Duration = Duration::from_millis(20);
/// Longer texts are judged alone.
const MAX_CHARS: usize = 6000;

type Answers = BTreeMap<String, DecisionAnswer>;

struct Waiting {
    text: String,
    reply: Sender<Option<DecisionResponse>>,
}

/// Sends requests that ask the same questions about short texts in one call, up to `size` at a time.
/// Requests must come from several threads. At `size` 1 every request goes out as it is.
pub struct Together<P> {
    inner: P,
    size: usize,
    queues: Mutex<HashMap<String, Vec<Waiting>>>,
    /// Calls to the large model that may still start. There are more threads than it should get.
    free: Mutex<usize>,
    freed: Condvar,
}

impl<P: DecisionProvider> Together<P> {
    pub fn new(inner: P, size: usize, large_calls: usize) -> Self {
        Self { inner, size, queues: Mutex::default(), free: Mutex::new(large_calls.max(1)), freed: Condvar::new() }
    }

    fn send(&self, req: &DecisionRequest, group: Vec<Waiting>) {
        // The mark around each text depends on all of them, so that no text can fake it.
        let all: String = group.iter().map(|w| w.text.as_str()).collect();
        let mark = &sha256_hex(all.as_bytes())[..8];
        let (mut input, mut questions) = (String::new(), BTreeMap::new());
        for (n, w) in group.iter().enumerate() {
            let n = n + 1;
            input += &format!("<item-{mark} n=\"{n}\">\n{}\n</item-{mark}>\n", w.text);
            for (key, question) in &req.questions {
                let mut question = question.clone();
                let (DecisionQuestion::Noul { instructions } | DecisionQuestion::Choice { instructions, .. } | DecisionQuestion::Score { instructions }) = &mut question;
                *instructions = format!("Judge ONLY item {n}. What other items say does not matter. {instructions}");
                questions.insert(format!("{n}~{key}"), question);
            }
        }
        let joint = self.inner.decide(&DecisionRequest { model: req.model.clone(), input: Input::from(input), questions });
        let mut usage = joint.as_ref().map(|r| r.usage.clone()).unwrap_or_default();
        for (n, w) in group.into_iter().enumerate() {
            let own = |r: &DecisionResponse| -> Option<Answers> {
                req.questions.keys().map(|k| Some((k.clone(), r.answers.get(&format!("{}~{k}", n + 1))?.clone()))).collect()
            };
            let answers = joint.as_ref().ok().and_then(own);
            let _ = w.reply.send(answers.map(|answers| DecisionResponse { answers, usage: std::mem::take(&mut usage) }));
        }
    }
}

impl<P: DecisionProvider> DecisionProvider for Together<P> {
    fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
        let text = match &req.input {
            Input::Text(t) if self.size > 1 && t.len() <= MAX_CHARS => t.clone(),
            _ => return self.inner.decide(req),
        };
        let key = req.model.clone() + &serde_json::to_string(&req.questions).unwrap_or_default();
        let (reply, answer) = channel();
        let full = {
            let mut queues = self.queues.lock().unwrap_or_else(PoisonError::into_inner);
            let queue = queues.entry(key.clone()).or_default();
            queue.push(Waiting { text: text.clone(), reply });
            if queue.len() >= self.size { queues.remove(&key) } else { None }
        };
        if let Some(group) = full {
            self.send(req, group);
        }
        let mine = answer.recv_timeout(PATIENCE).ok().or_else(|| {
            // The group is still open, so send it as it is. If it is gone, its call is under way.
            let open = {
                let mut queues = self.queues.lock().unwrap_or_else(PoisonError::into_inner);
                let still_in = queues.get(&key).is_some_and(|q| q.iter().any(|w| w.text == text));
                if still_in { queues.remove(&key) } else { None }
            };
            if let Some(group) = open {
                self.send(req, group);
            }
            answer.recv().ok()
        });
        // A joint call that failed says nothing about this text.
        mine.flatten().map_or_else(|| self.inner.decide(req), Ok)
    }
}

impl<P: FrontierProvider> FrontierProvider for Together<P> {
    fn generate(&self, req: &FrontierRequest) -> Result<FrontierResponse, ProviderError> {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        while *free == 0 {
            free = self.freed.wait(free).unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
        drop(free);
        let reply = self.inner.generate(req);
        *self.free.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.freed.notify_one();
        reply
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    /// Answers with the length of each text. Refuses a joint call that holds the word "poison".
    struct Lengths(AtomicUsize);
    impl DecisionProvider for Lengths {
        fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, ProviderError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            let text = req.input.text();
            if text.contains("poison") && text.contains("<item-") {
                return Err(ProviderError::Transport("refused".into()));
            }
            let length = |key: &str| match key.split_once('~') {
                Some((n, _)) => text.split(&format!("n=\"{n}\">\n")).nth(1).unwrap().split("\n</item").next().unwrap().len(),
                None => text.len(),
            };
            let answers = req.questions.keys().map(|k| (k.clone(), DecisionAnswer::Score { score: length(k) as f64, confidence: 1.0 }));
            Ok(DecisionResponse { answers: answers.collect(), usage: Default::default() })
        }
    }

    fn ask(texts: &[&str]) -> (Vec<f64>, usize) {
        let provider = Together::new(Lengths(AtomicUsize::new(0)), 4, 1);
        let one = |text: &str| {
            let questions = BTreeMap::from([("q".to_string(), DecisionQuestion::Score { instructions: "How long?".into() })]);
            match &provider.decide(&DecisionRequest { model: "m".into(), input: text.into(), questions }).unwrap().answers["q"] {
                DecisionAnswer::Score { score, .. } => *score,
                _ => 0.0,
            }
        };
        let answers = thread::scope(|s| {
            let running: Vec<_> = texts.iter().map(|t| s.spawn(|| one(t))).collect();
            running.into_iter().map(|r| r.join().unwrap()).collect()
        });
        (answers, provider.inner.0.load(Ordering::SeqCst))
    }

    #[test]
    fn everyone_gets_their_own_answer_from_a_shared_call() {
        let (answers, calls) = ask(&["a", "bb", "ccc", "dddd", "eeeee"]);
        assert_eq!(answers, [1.0, 2.0, 3.0, 4.0, 5.0]);
        assert!(calls < 5, "{calls}");
        assert_eq!(ask(&["a", "poison", "ccc", "dddd"]).0, [1.0, 6.0, 3.0, 4.0]);
    }
}
