# Real motion always needs a person at the station

No role, agent or remote call can start motion on a real arm alone. Starting needs a start token: proof that a person physically at the station gave the start. Operators and Admins may start sessions on stations they are assigned to, agents follow the same rules through the same API, and nothing an agent holds can stand in for the token. This is deliberate friction: a merged change can be reverted, a moving arm cannot.
